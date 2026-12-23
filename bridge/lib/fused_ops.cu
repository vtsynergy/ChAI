// ChAI fused conv-net kernels. See chai_fused_ops.h.
//
// BN-type ops: per-channel reduction (partials over a 2-D grid) -> per-channel
// finalize (one warp per channel) -> fused elementwise pass. Compared with the
// eager chain (cudnn BN -> relu [-> add -> relu]) this removes the intermediate
// activation round-trips in the forward pass and folds the ReLU mask into the
// BN backward reductions (no materialised masked gradient).
// NHWC tensors may be strided channel windows of wider buffers (row stride
// ld >= C), so a BN+ReLU can read and write a slice of a concatenated buffer in
// place. Max-pool kernels store the argmax as a 1-byte window offset.
// All indexing is int32: callers guarantee numel < 2^31.

#include "chai_fused_ops.h"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <math.h>

namespace {

constexpr int TX = 32, TY = 16, NT = TX * TY;   // 512-thread reduction blocks
constexpr int EW = 256;                         // elementwise block size
constexpr unsigned FULL = 0xffffffffu;

inline int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Number of row-partials per channel. Aim for ~4 resident blocks per SM while
// keeping >= 8 (NHWC) / 4 (NCHW) elements per thread.
int num_partials(const chai_geom_t& g) {
    const int64_t M = g.N * g.HW;
    const int64_t target = 4LL * (g.num_sms > 0 ? g.num_sms : 80);
    const int64_t gx  = g.cl ? cdiv(g.C, TX) : g.C;
    const int64_t cap = g.cl ? cdiv(M, TY * 8) : cdiv(M, NT * 4);
    int64_t P = target / gx;
    if (P > cap) P = cap;
    if (P < 1) P = 1;
    return (int)P;
}

// float4 NHWC reduction (k_relu_bwd_reduce4): each thread owns 4 adjacent
// channels, R4X threads span a row tile of 4*R4X channels, NT/R4X row lanes.
int r4x(const chai_geom_t& g) { return g.C <= 64 ? 16 : 32; }
int num_partials4(const chai_geom_t& g) {
    const int64_t M = g.N * g.HW, lx = r4x(g), ly = NT / lx;
    const int64_t target = 4LL * (g.num_sms > 0 ? g.num_sms : 80);
    const int64_t gx = cdiv(g.C, 4 * lx), cap = cdiv(M, ly * 4);
    int64_t P = target / gx;
    if (P > cap) P = cap;
    if (P < 1) P = 1;
    return (int)P;
}

dim3 red_grid(const chai_geom_t& g, int P) {
    return g.cl ? dim3((unsigned)cdiv(g.C, TX), (unsigned)P) : dim3((unsigned)g.C, (unsigned)P);
}

int ew_grid(int64_t n, int sms) {
    int64_t b = cdiv(n, EW), cap = 16LL * (sms > 0 ? sms : 80);
    return (int)(b < cap ? (b > 0 ? b : 1) : cap);
}

bool aligned16(const void* p) { return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Logical position of one element. NHWC: row m (= n*HW + s) and channel c, the
// address in a tensor with row stride ld is m*ld + c. NCHW: linear index.
struct Pos { int m, c, lin; };
template <bool CL>
__device__ __forceinline__ int at_(const Pos& q, int ld) { return CL ? q.m * ld + q.c : q.lin; }

template <bool CL>
__device__ __forceinline__ Pos pos_of(int i, int C, int HW) {
    if (CL) { const int m = i / C; return Pos{m, i - m * C, i}; }
    return Pos{0, (i / HW) % C, i};
}

// Reduction-block helpers. NHWC: block = 32 channels x 16 row-lanes (a warp
// reads 32 consecutive channels). NCHW: block = one channel, 512 threads stride
// over the N*HW elements of that channel.

template <bool CL>
__device__ __forceinline__ int red_channel(int C) {
    if (CL) { const int c = blockIdx.x * TX + threadIdx.x; return c < C ? c : -1; }
    return blockIdx.x;
}

template <bool CL>
__device__ __forceinline__ bool red_writer() {
    return CL ? threadIdx.y == 0 : (threadIdx.x == 0 && threadIdx.y == 0);
}

template <bool CL, typename F>
__device__ __forceinline__ void red_visit(int C, int HW, int M, F f) {
    if (CL) {
        const int c = blockIdx.x * TX + threadIdx.x;
        if (c >= C) return;
        for (int m = blockIdx.y * TY + threadIdx.y; m < M; m += gridDim.y * TY) f(Pos{m, c, 0});
    } else {
        const int c = blockIdx.x;
        const int tid = threadIdx.y * TX + threadIdx.x;
        for (int j = blockIdx.y * NT + tid; j < M; j += gridDim.y * NT) {
            const int n = j / HW;
            f(Pos{0, c, (n * C + c) * HW + (j - n * HW)});
        }
    }
}

// First element a thread visits in red_visit; false if it visits none.
template <bool CL>
__device__ __forceinline__ bool red_first(int C, int HW, int M, Pos& q) {
    if (CL) {
        const int c = blockIdx.x * TX + threadIdx.x, m = blockIdx.y * TY + threadIdx.y;
        q = Pos{m, c, 0};
        return c < C && m < M;
    }
    const int j = blockIdx.y * NT + threadIdx.y * TX + threadIdx.x;
    if (j >= M) return false;
    const int c = blockIdx.x, n = j / HW;
    q = Pos{0, c, (n * C + c) * HW + (j - n * HW)};
    return true;
}

// Reduce across the block's row-lanes (NHWC: per channel column; NCHW: all
// 512 threads). Every thread must call it; the result is returned to all.
template <bool CL, typename T, typename Comb>
__device__ __forceinline__ T block_reduce(T v, Comb comb) {
    __shared__ __align__(16) unsigned char raw[NT * sizeof(T)];
    T* sh = reinterpret_cast<T*>(raw);
    const int tx = threadIdx.x, ty = threadIdx.y;
    sh[ty * TX + tx] = v;
    __syncthreads();
    for (int off = TY / 2; off > 0; off >>= 1) {
        if (ty < off) sh[ty * TX + tx] = comb(sh[ty * TX + tx], sh[(ty + off) * TX + tx]);
        __syncthreads();
    }
    if (!CL) {
        for (int off = TX / 2; off > 0; off >>= 1) {
            if (ty == 0 && tx < off) sh[tx] = comb(sh[tx], sh[tx + off]);
            __syncthreads();
        }
        return sh[0];
    }
    return sh[tx];
}

// Welford/Chan partial statistics.
struct Stat { float n, mean, m2; };
__device__ __forceinline__ Stat stat_comb(const Stat& a, const Stat& b) {
    if (b.n == 0.f) return a;
    if (a.n == 0.f) return b;
    const float n = a.n + b.n, d = b.mean - a.mean, wb = b.n / n;
    return {n, a.mean + d * wb, a.m2 + b.m2 + d * d * a.n * wb};
}
struct Sum2 { float a, b; };
__device__ __forceinline__ Sum2 sum_comb(const Sum2& x, const Sum2& y) { return {x.a + y.a, x.b + y.b}; }

__device__ __forceinline__ float relu_f(float v) { return v <= 0.f ? 0.f : v; }  // NaN-propagating like at::relu

// Forward: batch statistics.

template <bool CL>
__global__ void k_bn_stats(const float* __restrict__ x, int ldx, int C, int HW, int M, int P,
                           float* __restrict__ pn, float* __restrict__ pmean, float* __restrict__ pm2) {
    // Shifted sums around a per-thread pivot (first element seen), converted to
    // (n, mean, M2) and Chan-combined: cheap per element, no E[x^2]-E[x]^2 loss.
    // The pivot is loaded before the loop, since a first-element branch inside
    // the loop costs memory bandwidth.
    Pos q0;
    const float pivot = red_first<CL>(C, HW, M, q0) ? x[at_<CL>(q0, ldx)] : 0.f;
    float s1 = 0.f, s2 = 0.f, cnt = 0.f;
    red_visit<CL>(C, HW, M, [&](const Pos& q) {
        const float d = x[at_<CL>(q, ldx)] - pivot;
        s1 += d; s2 = fmaf(d, d, s2); cnt += 1.f;
    });
    Stat st{cnt, 0.f, 0.f};
    if (cnt > 0.f) { st.mean = pivot + s1 / cnt; st.m2 = fmaxf(s2 - s1 * s1 / cnt, 0.f); }
    st = block_reduce<CL>(st, stat_comb);
    const int c = red_channel<CL>(C);
    if (c >= 0 && red_writer<CL>()) {
        const int o = c * P + blockIdx.y;
        pn[o] = st.n; pmean[o] = st.mean; pm2[o] = st.m2;
    }
}

// One warp per channel (block 32 x 8).
__global__ void k_bn_fwd_finalize(const float* __restrict__ pn, const float* __restrict__ pmean,
                                  const float* __restrict__ pm2, int C, int P, float Mf,
                                  const float* __restrict__ gamma, const float* __restrict__ beta,
                                  float* running_mean, float* running_var, float momentum, float eps,
                                  float* __restrict__ save_mean, float* __restrict__ save_invstd,
                                  float* __restrict__ scale, float* __restrict__ shift) {
    const int c = blockIdx.x * blockDim.y + threadIdx.y;
    if (c >= C) return;  // uniform per warp
    Stat acc{0.f, 0.f, 0.f};
    for (int p = threadIdx.x; p < P; p += 32)
        acc = stat_comb(acc, Stat{pn[c * P + p], pmean[c * P + p], pm2[c * P + p]});
    for (int off = 16; off > 0; off >>= 1) {
        Stat o{__shfl_down_sync(FULL, acc.n, off), __shfl_down_sync(FULL, acc.mean, off),
               __shfl_down_sync(FULL, acc.m2, off)};
        acc = stat_comb(acc, o);
    }
    if (threadIdx.x != 0) return;
    const float mean = acc.mean, var = acc.m2 / acc.n;          // biased (normalisation)
    const float invstd = 1.f / sqrtf(var + eps);
    const float ga = gamma ? gamma[c] : 1.f, be = beta ? beta[c] : 0.f;
    save_mean[c] = mean;
    save_invstd[c] = invstd;
    scale[c] = ga * invstd;
    shift[c] = be - mean * ga * invstd;
    if (running_mean) running_mean[c] = (1.f - momentum) * running_mean[c] + momentum * mean;
    if (running_var)  running_var[c]  = (1.f - momentum) * running_var[c]
                                        + momentum * var * (Mf / fmaxf(Mf - 1.f, 1.f));  // unbiased
}

// Forward: y = relu(x*scale[c] + shift[c] [+ res]). SCALE false: scale is 1
// (bias+ReLU). VEC: float4 path (all 4 lanes share or adjoin channels).
// RAFF: the residual is itself batch-normalized, res*rscale[c] + rshift[c]
// (ResNet downsample branch), so its BN output is never materialized.

template <bool CL, bool RES, bool SCALE, bool VEC, bool RAFF = false>
__global__ void k_affine_relu(const float* __restrict__ x, int ldx, const float* __restrict__ res, int ldr,
                              const float* __restrict__ scale, const float* __restrict__ shift,
                              float* __restrict__ y, int ldy, int total, int C, int HW,
                              const float* __restrict__ rscale = nullptr,
                              const float* __restrict__ rshift = nullptr) {
    const int stride = gridDim.x * blockDim.x;
    if (VEC) {
        const int nv = total >> 2;
        for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < nv; k += stride) {
            const Pos q = pos_of<CL>(k << 2, C, HW);
            const float4 v = *reinterpret_cast<const float4*>(x + at_<CL>(q, ldx));
            float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
            if (RES) r = *reinterpret_cast<const float4*>(res + at_<CL>(q, ldr));
            float o[4] = {v.x, v.y, v.z, v.w};
            const float rr[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = CL ? q.c + j : q.c;
                float t = SCALE ? fmaf(o[j], scale[c], shift[c]) : o[j] + shift[c];
                if (RES) t += RAFF ? fmaf(rr[j], rscale[c], rshift[c]) : rr[j];
                o[j] = relu_f(t);
            }
            *reinterpret_cast<float4*>(y + at_<CL>(q, ldy)) = make_float4(o[0], o[1], o[2], o[3]);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
            const Pos q = pos_of<CL>(i, C, HW);
            const float xv = x[at_<CL>(q, ldx)];
            float t = SCALE ? fmaf(xv, scale[q.c], shift[q.c]) : xv + shift[q.c];
            if (RES) { const float rv = res[at_<CL>(q, ldr)];
                       t += RAFF ? fmaf(rv, rscale[q.c], rshift[q.c]) : rv; }
            y[at_<CL>(q, ldy)] = relu_f(t);
        }
    }
}

// Backward: g' = gy * [y > 0] folded into the per-channel reductions
//   a = sum g'            (dbeta / dbias)
//   b = sum g' (x - mean) (dgamma * std)
// WRITE_GP: also store g' (residual grad, or dx for bias+ReLU).
// GY2: the incoming gradient is gy + gy2 (two consumers of y). The sum that
// autograd would form with a separate add kernel is taken here.

template <bool CL, bool HAS_X, bool WRITE_GP, bool GY2 = false>
__global__ void k_relu_bwd_reduce(const float* __restrict__ gy, int ldg, const float* __restrict__ y, int ldy,
                                  const float* __restrict__ x, int ldx, const float* __restrict__ mean,
                                  int C, int HW, int M, int P, float* __restrict__ gp, int ldq,
                                  float* __restrict__ pa, float* __restrict__ pb,
                                  const float* __restrict__ gy2 = nullptr) {
    const int c = red_channel<CL>(C);
    const float mu = (HAS_X && c >= 0) ? mean[c] : 0.f;
    float sa = 0.f, sb = 0.f;
    red_visit<CL>(C, HW, M, [&](const Pos& q) {
        const int ig = at_<CL>(q, ldg);
        const float g = y[at_<CL>(q, ldy)] <= 0.f ? 0.f : (GY2 ? gy[ig] + gy2[ig] : gy[ig]);
        if (WRITE_GP) gp[at_<CL>(q, ldq)] = g;
        sa += g;
        if (HAS_X) sb = fmaf(g, x[at_<CL>(q, ldx)] - mu, sb);
    });
    const Sum2 s = block_reduce<CL>(Sum2{sa, sb}, sum_comb);
    if (c >= 0 && red_writer<CL>()) {
        const int o = c * P + blockIdx.y;
        pa[o] = s.a;
        if (HAS_X) pb[o] = s.b;
    }
}

// NHWC float4 version of k_relu_bwd_reduce<true, true, true, GY2> (BN, g' stored),
// 1-D block of NT threads: lane tx = tid % LX owns channels 4*(blockIdx.x*LX+tx)+0..3,
// row lane ty = tid / LX. Requires C % 4 == 0, row strides % 4 == 0, 16-B aligned
// pointers. Partials layout as k_relu_bwd_reduce (P from num_partials4).
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float f4at(const float4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

// HAS_X == false: bias+ReLU backward (only the masked sum, no x term).
template <int LX, bool GY2, bool HAS_X = true>
__global__ void k_relu_bwd_reduce4(const float* __restrict__ gy, int ldg, const float* __restrict__ y, int ldy,
                                   const float* __restrict__ x, int ldx, const float* __restrict__ mean,
                                   int C, int M, int P, float* __restrict__ gp, int ldq,
                                   float* __restrict__ pa, float* __restrict__ pb,
                                   const float* __restrict__ gy2) {
    constexpr int LY = NT / LX;
    const int tx = threadIdx.x % LX, ty = threadIdx.x / LX;
    const int c = (blockIdx.x * LX + tx) * 4;
    float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f};
    if (c < C) {
        const float4 mu = HAS_X ? ld4(mean + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int m = blockIdx.y * LY + ty; m < M; m += gridDim.y * LY) {
            const float4 yv = ld4(y + m * ldy + c), gv = ld4(gy + m * ldg + c);
            const float4 xv = HAS_X ? ld4(x + m * ldx + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 g2 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (GY2) g2 = ld4(gy2 + m * ldg + c);
            float g[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                g[j] = f4at(yv, j) <= 0.f ? 0.f : (GY2 ? f4at(gv, j) + f4at(g2, j) : f4at(gv, j));
            *reinterpret_cast<float4*>(gp + m * ldq + c) = make_float4(g[0], g[1], g[2], g[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) { sa[j] += g[j]; if (HAS_X) sb[j] = fmaf(g[j], f4at(xv, j) - f4at(mu, j), sb[j]); }
        }
    }
    __shared__ Sum2 sh[NT];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sh[ty * LX + tx] = Sum2{sa[j], sb[j]};
        __syncthreads();
        for (int off = LY / 2; off > 0; off >>= 1) {
            if (ty < off) sh[ty * LX + tx] = sum_comb(sh[ty * LX + tx], sh[(ty + off) * LX + tx]);
            __syncthreads();
        }
        if (ty == 0 && c < C) { const int o = (c + j) * P + blockIdx.y; pa[o] = sh[tx].a; if (HAS_X) pb[o] = sh[tx].b; }
        __syncthreads();
    }
}

// One warp per channel. BN: dgamma/dbeta + dx coefficients
//   dx = ka*g' - kb*(x - mean) + kd,  ka = gamma*invstd,
//   kb = ka*invstd^2*sum(g'(x-mean))/M,  kd = -ka*sum(g')/M.
// !BN (bias+ReLU): dbias = sum g'.
template <bool BN>
__global__ void k_bwd_finalize(const float* __restrict__ pa, const float* __restrict__ pb,
                               int C, int P, float Mf, const float* __restrict__ gamma,
                               const float* __restrict__ invstd, float* dgamma, float* dbeta,
                               float* __restrict__ ka, float* __restrict__ kb, float* __restrict__ kd) {
    const int c = blockIdx.x * blockDim.y + threadIdx.y;
    if (c >= C) return;
    float sa = 0.f, sb = 0.f;
    for (int p = threadIdx.x; p < P; p += 32) {
        sa += pa[c * P + p];
        if (BN) sb += pb[c * P + p];
    }
    for (int off = 16; off > 0; off >>= 1) {
        sa += __shfl_down_sync(FULL, sa, off);
        if (BN) sb += __shfl_down_sync(FULL, sb, off);
    }
    if (threadIdx.x != 0) return;
    if (!BN) { dbeta[c] = sa; return; }
    const float is = invstd[c], ga = gamma ? gamma[c] : 1.f, a = ga * is;
    if (dgamma) dgamma[c] = sb * is;
    if (dbeta)  dbeta[c]  = sa;
    ka[c] = a;
    kb[c] = a * is * is * sb / Mf;
    kd[c] = -a * sa / Mf;
}

// ADD (NHWC only): dx += ga, a second gradient of x read in the same pass.
template <bool CL, bool FROM_GP, bool VEC, bool ADD = false>
__global__ void k_bn_bwd_apply(const float* __restrict__ gy, int ldg, const float* __restrict__ y, int ldy,
                               const float* __restrict__ gp, int ldq, const float* __restrict__ x, int ldx,
                               const float* __restrict__ mean, const float* __restrict__ ka,
                               const float* __restrict__ kb, const float* __restrict__ kd,
                               float* __restrict__ dx, int ldd, int total, int C, int HW,
                               const float* __restrict__ ga = nullptr, int lda = 0) {
    const int stride = gridDim.x * blockDim.x;
    if (VEC) {
        const int nv = total >> 2;
        for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < nv; k += stride) {
            const Pos q = pos_of<CL>(k << 2, C, HW);
            const float4 xv = *reinterpret_cast<const float4*>(x + at_<CL>(q, ldx));
            float g[4];
            if (FROM_GP) {
                const float4 t = *reinterpret_cast<const float4*>(gp + at_<CL>(q, ldq));
                g[0] = t.x; g[1] = t.y; g[2] = t.z; g[3] = t.w;
            } else {
                const float4 t = *reinterpret_cast<const float4*>(gy + at_<CL>(q, ldg));
                const float4 m = *reinterpret_cast<const float4*>(y + at_<CL>(q, ldy));
                g[0] = m.x <= 0.f ? 0.f : t.x; g[1] = m.y <= 0.f ? 0.f : t.y;
                g[2] = m.z <= 0.f ? 0.f : t.z; g[3] = m.w <= 0.f ? 0.f : t.w;
            }
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            float o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = CL ? q.c + j : q.c;
                o[j] = fmaf(ka[c], g[j], fmaf(-kb[c], xs[j] - mean[c], kd[c]));
            }
            if (ADD) {
                const float4 a = *reinterpret_cast<const float4*>(ga + at_<CL>(q, lda));
                o[0] += a.x; o[1] += a.y; o[2] += a.z; o[3] += a.w;
            }
            *reinterpret_cast<float4*>(dx + at_<CL>(q, ldd)) = make_float4(o[0], o[1], o[2], o[3]);
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
            const Pos q = pos_of<CL>(i, C, HW);
            const int c = q.c;
            const float g = FROM_GP ? gp[at_<CL>(q, ldq)]
                                    : (y[at_<CL>(q, ldy)] <= 0.f ? 0.f : gy[at_<CL>(q, ldg)]);
            float o = fmaf(ka[c], g, fmaf(-kb[c], x[at_<CL>(q, ldx)] - mean[c], kd[c]));
            if (ADD) o += ga[at_<CL>(q, lda)];
            dx[at_<CL>(q, ldd)] = o;
        }
    }
}

// Max-pool, NHWC contiguous, dilation 1, floor mode. The argmax is stored as a
// 1-byte offset inside the window (kh*K + kw) instead of an int64 index.
// BIAS: y = relu(max(x + bias[c])), the epilogue of a bias-free convolution
// (max over x+bias with the same rounding as the unfused relu(x+b) -> pool).

template <bool BIAS, bool VEC>
__global__ void k_maxpool_fwd(const float* __restrict__ x, const float* __restrict__ bias,
                              int N, int H, int W, int C, int OH, int OW, int K, int S, int Pd,
                              float* __restrict__ y, uint8_t* __restrict__ off) {
    constexpr int L = VEC ? 4 : 1;
    const int CV = C / L;
    const int total = N * OH * OW * CV;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
        const int cg = t % CV;
        int r = t / CV;
        const int ow = r % OW; r /= OW;
        const int oh = r % OH;
        const int n = r / OH;
        const int c = cg * L;
        float b[L], best[L];
        int arg[L];
#pragma unroll
        for (int l = 0; l < L; ++l) { b[l] = BIAS ? bias[c + l] : 0.f; best[l] = -INFINITY; arg[l] = 0; }
        const int h0 = oh * S - Pd, w0 = ow * S - Pd;
        for (int kh = 0; kh < K; ++kh) {
            const int ih = h0 + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < K; ++kw) {
                const int iw = w0 + kw;
                if (iw < 0 || iw >= W) continue;
                const float* px = x + ((n * H + ih) * W + iw) * C + c;
                float v[L];
                if (VEC) { const float4 t4 = *reinterpret_cast<const float4*>(px);
                           v[0] = t4.x; v[L > 1 ? 1 : 0] = t4.y; v[L > 2 ? 2 : 0] = t4.z; v[L > 3 ? 3 : 0] = t4.w; }
                else v[0] = px[0];
#pragma unroll
                for (int l = 0; l < L; ++l) {
                    const float vv = BIAS ? v[l] + b[l] : v[l];
                    if (vv > best[l] || isnan(vv)) { best[l] = vv; arg[l] = kh * K + kw; }
                }
            }
        }
        const int o = ((n * OH + oh) * OW + ow) * C + c;
        if (VEC) {
            *reinterpret_cast<float4*>(y + o) = BIAS
                ? make_float4(relu_f(best[0]), relu_f(best[L > 1 ? 1 : 0]), relu_f(best[L > 2 ? 2 : 0]), relu_f(best[L > 3 ? 3 : 0]))
                : make_float4(best[0], best[L > 1 ? 1 : 0], best[L > 2 ? 2 : 0], best[L > 3 ? 3 : 0]);
            *reinterpret_cast<uchar4*>(off + o) = make_uchar4((uint8_t)arg[0], (uint8_t)arg[L > 1 ? 1 : 0],
                                                              (uint8_t)arg[L > 2 ? 2 : 0], (uint8_t)arg[L > 3 ? 3 : 0]);
        } else {
            y[o] = BIAS ? relu_f(best[0]) : best[0];
            off[o] = (uint8_t)arg[0];
        }
    }
}

// Gather-style backward: each input element sums the gradients of the output
// windows whose stored argmax is that element. Every dx element is written
// exactly once (no zero-fill, no atomics). MASK: gradient passes only where the
// pooled output is > 0 (ReLU folded in). ACC: dx += result (fused gradient
// accumulation, e.g. a tensor consumed by both a convolution and this pool).
template <bool MASK, bool ACC, bool VEC>
__global__ void k_maxpool_bwd(const float* __restrict__ gy, const float* __restrict__ ym,
                              const uint8_t* __restrict__ off, int N, int H, int W, int C,
                              int OH, int OW, int K, int S, int Pd, float* __restrict__ dx) {
    constexpr int L = VEC ? 4 : 1;
    const int CV = C / L;
    const int total = N * H * W * CV;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x) {
        const int cg = t % CV;
        int r = t / CV;
        const int iw = r % W; r /= W;
        const int ih = r % H;
        const int n = r / H;
        const int c = cg * L;
        const int oh_lo = (ih + Pd < K) ? 0 : (ih + Pd - K) / S + 1;
        const int oh_hi = min((ih + Pd) / S, OH - 1);
        const int ow_lo = (iw + Pd < K) ? 0 : (iw + Pd - K) / S + 1;
        const int ow_hi = min((iw + Pd) / S, OW - 1);
        float acc[L];
#pragma unroll
        for (int l = 0; l < L; ++l) acc[l] = 0.f;
        for (int oh = oh_lo; oh <= oh_hi; ++oh) {
            const int kh = ih + Pd - oh * S;
            for (int ow = ow_lo; ow <= ow_hi; ++ow) {
                const int target = kh * K + (iw + Pd - ow * S);
                const int o = ((n * OH + oh) * OW + ow) * C + c;
                float g[L], m[L];
                int f[L];
                if (VEC) {
                    const float4 g4 = *reinterpret_cast<const float4*>(gy + o);
                    const uchar4 u4 = *reinterpret_cast<const uchar4*>(off + o);
                    g[0] = g4.x; g[L > 1 ? 1 : 0] = g4.y; g[L > 2 ? 2 : 0] = g4.z; g[L > 3 ? 3 : 0] = g4.w;
                    f[0] = u4.x; f[L > 1 ? 1 : 0] = u4.y; f[L > 2 ? 2 : 0] = u4.z; f[L > 3 ? 3 : 0] = u4.w;
                    if (MASK) {
                        const float4 m4 = *reinterpret_cast<const float4*>(ym + o);
                        m[0] = m4.x; m[L > 1 ? 1 : 0] = m4.y; m[L > 2 ? 2 : 0] = m4.z; m[L > 3 ? 3 : 0] = m4.w;
                    }
                } else {
                    g[0] = gy[o]; f[0] = off[o];
                    if (MASK) m[0] = ym[o];
                }
#pragma unroll
                for (int l = 0; l < L; ++l)
                    if (f[l] == target && (!MASK || !(m[l] <= 0.f))) acc[l] += g[l];
            }
        }
        const int i = ((n * H + ih) * W + iw) * C + c;
        if (VEC) {
            float4 a4 = make_float4(acc[0], acc[L > 1 ? 1 : 0], acc[L > 2 ? 2 : 0], acc[L > 3 ? 3 : 0]);
            if (ACC) { const float4 d = *reinterpret_cast<const float4*>(dx + i);
                       a4.x += d.x; a4.y += d.y; a4.z += d.z; a4.w += d.w; }
            *reinterpret_cast<float4*>(dx + i) = a4;
        } else {
            dx[i] = ACC ? dx[i] + acc[0] : acc[0];
        }
    }
}

// 2x2 / stride-2 average pool, NHWC contiguous, H and W even (DenseNet
// transitions). One thread per output float4 (fwd) or input float4 (bwd).
// Forward sums in ATen's order (row by row), then divides by 4.

__global__ void k_avgpool2_fwd(const float4* __restrict__ x, int N, int H, int W, int C4, float4* __restrict__ y) {
    const int OH = H / 2, OW = W / 2;
    const long total = (long)N * OH * OW * C4;
    for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
        const int c = (int)(t % C4);
        long r = t / C4;
        const int ow = (int)(r % OW); r /= OW;
        const int oh = (int)(r % OH);
        const long n = r / OH;
        const long i00 = ((n * H + 2 * oh) * W + 2 * ow) * C4 + c, i10 = i00 + (long)W * C4;
        const float4 a = x[i00], b = x[i00 + C4], e = x[i10], f = x[i10 + C4];
        float4 s = a;
        s.x += b.x; s.y += b.y; s.z += b.z; s.w += b.w;
        s.x += e.x; s.y += e.y; s.z += e.z; s.w += e.w;
        s.x += f.x; s.y += f.y; s.z += f.z; s.w += f.w;
        y[t] = make_float4(s.x / 4.f, s.y / 4.f, s.z / 4.f, s.w / 4.f);
    }
}

__global__ void k_avgpool2_bwd(const float4* __restrict__ gy, int N, int H, int W, int C4, float4* __restrict__ dx) {
    const int OH = H / 2, OW = W / 2;
    const long total = (long)N * H * W * C4;
    for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
        const int c = (int)(t % C4);
        long r = t / C4;
        const int w = (int)(r % W); r /= W;
        const int h = (int)(r % H);
        const long n = r / H;
        const float4 g = gy[((n * OH + h / 2) * OW + w / 2) * C4 + c];
        dx[t] = make_float4(g.x / 4.f, g.y / 4.f, g.z / 4.f, g.w / 4.f);
    }
}

// LayerNorm over the last dim D with the residual add folded in (pre-LN
// transformers):  s = x + (d [+ bias]),  y = (s - mean) * rstd * gamma + beta.
// One warp per row. Lane l holds columns 4*(32k + l) .. +3 for k < NV
// (D % 4 == 0, D <= 128 * NV), so the row stays in registers between the two
// statistics passes and the output pass. gamma/beta/bias may be null.

constexpr int LN_WPB = 8;  // warps (rows in flight) per block

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ void st4(float* p, const float4& v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 mul4(const float4& a, const float4& b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
__device__ __forceinline__ float hsum4(const float4& a) { return (a.x + a.y) + (a.z + a.w); }
__device__ __forceinline__ float4 ld4_or(const float* p, int c, float v) { return p ? ld4(p + c) : make_float4(v, v, v, v); }

template <int NV>
__global__ void k_add_ln_fwd(const float* __restrict__ x, const float* __restrict__ d,
                             const float* __restrict__ bias, const float* __restrict__ gamma,
                             const float* __restrict__ beta, int R, int D, float eps,
                             float* __restrict__ s, float* __restrict__ y,
                             float* __restrict__ mean, float* __restrict__ rstd) {
    const int lane = threadIdx.x & 31;
    const float invD = 1.f / (float)D;
    for (int r = blockIdx.x * LN_WPB + (threadIdx.x >> 5); r < R; r += gridDim.x * LN_WPB) {
        const size_t base = (size_t)r * D;
        float4 v[NV];
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = (k * 32 + lane) * 4;
            v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c < D) {
                float4 t = ld4(d + base + c);
                if (bias) t = add4(t, ld4(bias + c));        // (d + bias) first, as addmm then add
                v[k] = add4(ld4(x + base + c), t);
                st4(s + base + c, v[k]);
                sum += hsum4(v[k]);
            }
        }
        const float mu = warp_sum(sum) * invD;
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k)
            if ((k * 32 + lane) * 4 < D) {
                const float a = v[k].x - mu, b = v[k].y - mu, e = v[k].z - mu, f = v[k].w - mu;
                sq += (a * a + b * b) + (e * e + f * f);
            }
        const float rs = rsqrtf(warp_sum(sq) * invD + eps);
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = (k * 32 + lane) * 4;
            if (c < D) {
                const float4 g = ld4_or(gamma, c, 1.f), b = ld4_or(beta, c, 0.f);
                st4(y + base + c, make_float4(fmaf((v[k].x - mu) * rs, g.x, b.x), fmaf((v[k].y - mu) * rs, g.y, b.y),
                                              fmaf((v[k].z - mu) * rs, g.z, b.z), fmaf((v[k].w - mu) * rs, g.w, b.w)));
            }
        }
        if (lane == 0) { mean[r] = mu; rstd[r] = rs; }
    }
}

// Backward. xhat = (s - mean) * rstd, g = gy * gamma:
//   gx = rstd * (g - mean_row(g) - xhat * mean_row(g * xhat)) [+ gs]
// gx is the gradient of both x and d (and of bias, summed over rows). Column
// partials of this block (sum gy*xhat, sum gy, sum gx) go to part[block][3][D]
// in a fixed warp order (deterministic); k_ln_colsum adds the blocks.
template <int NV, bool GS>
__global__ void k_add_ln_bwd(const float* __restrict__ gy, const float* __restrict__ gs,
                             const float* __restrict__ s, const float* __restrict__ gamma,
                             const float* __restrict__ mean, const float* __restrict__ rstd,
                             int R, int D, float* __restrict__ gx, float* __restrict__ part) {
    extern __shared__ float shp[];  // [3][D]
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float invD = 1.f / (float)D;
    float4 pg[NV], pb[NV], pd[NV], ga[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {
        const int c = (k * 32 + lane) * 4;
        pg[k] = pb[k] = pd[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        ga[k] = c < D ? ld4_or(gamma, c, 1.f) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    for (int r = blockIdx.x * LN_WPB + w; r < R; r += gridDim.x * LN_WPB) {
        const size_t base = (size_t)r * D;
        const float mu = mean[r], rs = rstd[r];
        float4 xh[NV], g[NV];
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = (k * 32 + lane) * 4;
            xh[k] = g[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c < D) {
                const float4 sv = ld4(s + base + c), gv = ld4(gy + base + c);
                xh[k] = make_float4((sv.x - mu) * rs, (sv.y - mu) * rs, (sv.z - mu) * rs, (sv.w - mu) * rs);
                g[k] = mul4(gv, ga[k]);
                a += hsum4(g[k]);
                b += hsum4(mul4(g[k], xh[k]));
                pg[k] = add4(pg[k], mul4(gv, xh[k]));
                pb[k] = add4(pb[k], gv);
            }
        }
        a = warp_sum(a) * invD;
        b = warp_sum(b) * invD;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = (k * 32 + lane) * 4;
            if (c < D) {
                float4 o = make_float4(rs * (g[k].x - a - xh[k].x * b), rs * (g[k].y - a - xh[k].y * b),
                                       rs * (g[k].z - a - xh[k].z * b), rs * (g[k].w - a - xh[k].w * b));
                if (GS) o = add4(o, ld4(gs + base + c));
                st4(gx + base + c, o);
                pd[k] = add4(pd[k], o);
            }
        }
    }
    for (int j = 0; j < LN_WPB; ++j) {
        if (w == j) {
#pragma unroll
            for (int k = 0; k < NV; ++k) {
                const int c = (k * 32 + lane) * 4;
                if (c < D) {
                    float4* q0 = reinterpret_cast<float4*>(shp + c);
                    float4* q1 = reinterpret_cast<float4*>(shp + D + c);
                    float4* q2 = reinterpret_cast<float4*>(shp + 2 * D + c);
                    if (j == 0) { *q0 = pg[k]; *q1 = pb[k]; *q2 = pd[k]; }
                    else { *q0 = add4(*q0, pg[k]); *q1 = add4(*q1, pb[k]); *q2 = add4(*q2, pd[k]); }
                }
            }
        }
        __syncthreads();
    }
    float* out = part + (size_t)blockIdx.x * 3 * D;
    for (int i = threadIdx.x; i < 3 * D; i += blockDim.x) out[i] = shp[i];
}

// dgamma / dbeta / dbias = column sums of the per-block partials (null: skip).
__global__ void k_ln_colsum(const float* __restrict__ part, int nb, int D,
                            float* dgamma, float* dbeta, float* dbias) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * D) return;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) acc += part[(size_t)b * 3 * D + i];
    const int j = i / D;
    float* o = j == 0 ? dgamma : j == 1 ? dbeta : dbias;
    if (o) o[i - j * D] = acc;
}

// Column sums of three row-major [M, N] matrices in one launch (the bias
// gradients of the q, k, v projections): blockIdx.z picks the matrix; float4
// over columns (N % 4 == 0). Partials [3][N][P], summed by k_colsum3_fin.
struct Ptr3 { const float* p[3]; };
struct OutPtr3 { float* p[3]; };
template <int LX>
__global__ void k_colsum3(Ptr3 a, int M, int N, int P, float* __restrict__ part) {
    constexpr int LY = NT / LX;
    const int tx = threadIdx.x % LX, ty = threadIdx.x / LX;
    const int c = (blockIdx.x * LX + tx) * 4;
    const float* __restrict__ g = a.p[blockIdx.z];
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < N)
        for (int m = blockIdx.y * LY + ty; m < M; m += gridDim.y * LY) s = add4(s, ld4(g + (size_t)m * N + c));
    __shared__ float4 sh[NT];
    sh[ty * LX + tx] = s;
    __syncthreads();
    for (int off = LY / 2; off > 0; off >>= 1) {
        if (ty < off) sh[ty * LX + tx] = add4(sh[ty * LX + tx], sh[(ty + off) * LX + tx]);
        __syncthreads();
    }
    if (ty == 0 && c < N) {
        float* o = part + ((size_t)blockIdx.z * N + c) * P + blockIdx.y;
        const float4 r = sh[tx];
        o[0] = r.x; o[P] = r.y; o[2 * P] = r.z; o[3 * P] = r.w;
    }
}
__global__ void k_colsum3_fin(const float* __restrict__ part, int N, int P, OutPtr3 out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * N) return;
    float acc = 0.f;
    for (int p = 0; p < P; ++p) acc += part[(size_t)i * P + p];
    out.p[i / N][i % N] = acc;
}

// Workspace layout (floats): [3*C*P partials][4*C per-channel scratch].
struct WS {
    float *p0, *p1, *p2, *c0, *c1, *c2;
    WS(float* ws, int64_t C, int P) {
        const int64_t cp = C * P;
        p0 = ws; p1 = ws + cp; p2 = ws + 2 * cp;
        c0 = ws + 3 * cp; c1 = c0 + C; c2 = c1 + C;
    }
};

// Resolve NHWC row strides (0 -> contiguous, i.e. C). NCHW requires contiguous.
struct LD { int x, y, r, g, d, q, a; };
LD resolve(const chai_geom_t& g, const chai_ld_t& ld) {
    auto f = [&](int64_t v) { return (int)(v ? v : g.C); };
    return LD{f(ld.x), f(ld.y), f(ld.r), f(ld.g), f(ld.d), f(ld.q), f(ld.a)};
}
bool ld_vec_ok(const LD& l) { return (l.x | l.y | l.r | l.g | l.d | l.q | l.a) % 4 == 0; }

}  // namespace

// Host launchers.

// nsys --capture-range=cudaProfilerApi hooks (profile only the timed steps).
int chai_cuda_profiler_start() { return (int)cudaProfilerStart(); }
int chai_cuda_profiler_stop()  { return (int)cudaProfilerStop(); }

int64_t chai_fused_workspace_floats(const chai_geom_t& g) {
    const int P = num_partials(g), P4 = g.cl ? num_partials4(g) : 0;
    return 3 * g.C * (int64_t)(P > P4 ? P : P4) + 4 * g.C;
}

#define CHAI_VEC_OK(g) ((g).cl ? ((g).C % 4 == 0) : ((g).HW % 4 == 0))

int chai_bn_relu_fwd(const float* x, const float* residual, const float* gamma, const float* beta,
                     float* running_mean, float* running_var, float momentum, float eps,
                     const chai_geom_t& g, float* ws, float* save_mean, float* save_invstd,
                     float* y, void* stream, const chai_ld_t& ldin) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int C = (int)g.C, HW = (int)g.HW, M = (int)(g.N * g.HW), total = (int)(g.N * g.C * g.HW);
    const int P = num_partials(g);
    const LD l = resolve(g, ldin);
    WS w(ws, g.C, P);
    const dim3 rb(TX, TY), rg = red_grid(g, P);
    if (g.cl) k_bn_stats<true ><<<rg, rb, 0, s>>>(x, l.x, C, HW, M, P, w.p0, w.p1, w.p2);
    else      k_bn_stats<false><<<rg, rb, 0, s>>>(x, l.x, C, HW, M, P, w.p0, w.p1, w.p2);
    k_bn_fwd_finalize<<<(unsigned)cdiv(C, 8), dim3(32, 8), 0, s>>>(
        w.p0, w.p1, w.p2, C, P, (float)M, gamma, beta, running_mean, running_var,
        momentum, eps, save_mean, save_invstd, w.c0, w.c1);
    const bool vec = CHAI_VEC_OK(g) && (!g.cl || ld_vec_ok(l)) &&
                     aligned16(x) && aligned16(residual) && aligned16(y);
    const int eg = ew_grid(vec ? total / 4 : total, g.num_sms);
    const float *sc = w.c0, *sh = w.c1;
#define L_(CL, RES, VEC) k_affine_relu<CL, RES, true, VEC><<<eg, EW, 0, s>>>(x, l.x, residual, l.r, sc, sh, y, l.y, total, C, HW)
    if (residual) { if (g.cl) { if (vec) L_(true, true, true);  else L_(true, true, false);  }
                    else      { if (vec) L_(false, true, true); else L_(false, true, false); } }
    else          { if (g.cl) { if (vec) L_(true, false, true);  else L_(true, false, false);  }
                    else      { if (vec) L_(false, false, true); else L_(false, false, false); } }
#undef L_
    return (int)cudaGetLastError();
}

int chai_bn2_add_relu_fwd(const float* x, const float* gamma, const float* beta, float* running_mean,
                          float* running_var, const float* xr, const float* gamma_r, const float* beta_r,
                          float* running_mean_r, float* running_var_r, float momentum, float eps,
                          const chai_geom_t& g, float* ws, float* ws_r, float* save_mean, float* save_invstd,
                          float* save_mean_r, float* save_invstd_r, float* y, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int C = (int)g.C, HW = (int)g.HW, M = (int)(g.N * g.HW), total = (int)(g.N * g.C * g.HW);
    const int P = num_partials(g);
    WS w(ws, g.C, P), wr(ws_r, g.C, P);
    const dim3 rb(TX, TY), rg = red_grid(g, P);
    auto stats = [&](const float* in, WS& W, const float* ga, const float* be, float* rm, float* rv,
                     float* sm, float* si) {
        if (g.cl) k_bn_stats<true ><<<rg, rb, 0, s>>>(in, C, C, HW, M, P, W.p0, W.p1, W.p2);
        else      k_bn_stats<false><<<rg, rb, 0, s>>>(in, C, C, HW, M, P, W.p0, W.p1, W.p2);
        k_bn_fwd_finalize<<<(unsigned)cdiv(C, 8), dim3(32, 8), 0, s>>>(
            W.p0, W.p1, W.p2, C, P, (float)M, ga, be, rm, rv, momentum, eps, sm, si, W.c0, W.c1);
    };
    stats(x, w, gamma, beta, running_mean, running_var, save_mean, save_invstd);
    stats(xr, wr, gamma_r, beta_r, running_mean_r, running_var_r, save_mean_r, save_invstd_r);
    const bool vec = CHAI_VEC_OK(g) && aligned16(x) && aligned16(xr) && aligned16(y);
    const int eg = ew_grid(vec ? total / 4 : total, g.num_sms);
#define L_(CL, VEC) k_affine_relu<CL, true, true, VEC, true><<<eg, EW, 0, s>>>(x, C, xr, C, w.c0, w.c1, y, C, total, C, HW, wr.c0, wr.c1)
    if (g.cl) { if (vec) L_(true, true);  else L_(true, false);  }
    else      { if (vec) L_(false, true); else L_(false, false); }
#undef L_
    return (int)cudaGetLastError();
}

int chai_bn_relu_bwd(const float* gy, const float* y, const float* x, const float* gamma,
                     const float* save_mean, const float* save_invstd, const chai_geom_t& g,
                     float* ws, float* grad_res, float* dx, float* dgamma, float* dbeta,
                     void* stream, const chai_ld_t& ldin, const float* gy2, const float* gadd) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int C = (int)g.C, HW = (int)g.HW, M = (int)(g.N * g.HW), total = (int)(g.N * g.C * g.HW);
    const LD l = resolve(g, ldin);
    const bool wgp = grad_res != nullptr;
    if (gy2 && !wgp) return (int)cudaErrorInvalidValue;  // the summed g' must be stored
    // float4 reduction only when g' is stored (5 tensor passes). The plain
    // reduction uses the scalar kernel.
    const bool r4 = g.cl && wgp && g.C % 4 == 0 && ld_vec_ok(l) && aligned16(gy) && aligned16(gy2) &&
                    aligned16(y) && aligned16(x) && aligned16(grad_res) && aligned16(save_mean);
    const int P = r4 ? num_partials4(g) : num_partials(g);
    WS w(ws, g.C, P);
    if (r4) {
        const int lx = r4x(g);
        const dim3 g4((unsigned)cdiv(C, 4 * lx), (unsigned)P);
#define R4_(LX, G2) k_relu_bwd_reduce4<LX, G2><<<g4, NT, 0, s>>>(gy, l.g, y, l.y, x, l.x, save_mean, C, M, P, grad_res, l.q, w.p0, w.p1, gy2)
        if (lx == 16) { if (gy2) R4_(16, true); else R4_(16, false); }
        else          { if (gy2) R4_(32, true); else R4_(32, false); }
#undef R4_
    } else {
        const dim3 rb(TX, TY), rg = red_grid(g, P);
#define R_(CL, W, G2) k_relu_bwd_reduce<CL, true, W, G2><<<rg, rb, 0, s>>>(gy, l.g, y, l.y, x, l.x, save_mean, C, HW, M, P, grad_res, l.q, w.p0, w.p1, gy2)
        if (gy2)  { if (g.cl) R_(true, true, true); else R_(false, true, true); }
        else if (g.cl) { if (wgp) R_(true, true, false);  else R_(true, false, false);  }
        else           { if (wgp) R_(false, true, false); else R_(false, false, false); }
#undef R_
    }
    k_bwd_finalize<true><<<(unsigned)cdiv(C, 8), dim3(32, 8), 0, s>>>(
        w.p0, w.p1, C, P, (float)M, gamma, save_invstd, dgamma, dbeta, w.c0, w.c1, w.c2);
    if (gadd && !g.cl) return (int)cudaErrorInvalidValue;  // NHWC only
    const bool vec = CHAI_VEC_OK(g) && (!g.cl || ld_vec_ok(l)) && aligned16(gy) && aligned16(y) &&
                     aligned16(x) && aligned16(grad_res) && aligned16(dx) && aligned16(gadd);
    const int eg = ew_grid(vec ? total / 4 : total, g.num_sms);
#define A_(CL, GP, VEC, AD) k_bn_bwd_apply<CL, GP, VEC, AD><<<eg, EW, 0, s>>>(gy, l.g, y, l.y, grad_res, l.q, x, l.x, save_mean, w.c0, w.c1, w.c2, dx, l.d, total, C, HW, gadd, l.a)
    if (gadd) { if (wgp) { if (vec) A_(true, true, true, true);  else A_(true, true, false, true);  }
                else     { if (vec) A_(true, false, true, true); else A_(true, false, false, true); } }
    else if (wgp) { if (g.cl) { if (vec) A_(true, true, true, false);  else A_(true, true, false, false);  }
                    else      { if (vec) A_(false, true, true, false); else A_(false, true, false, false); } }
    else          { if (g.cl) { if (vec) A_(true, false, true, false);  else A_(true, false, false, false);  }
                    else      { if (vec) A_(false, false, true, false); else A_(false, false, false, false); } }
#undef A_
    return (int)cudaGetLastError();
}

int chai_bias_relu_fwd(const float* x, const float* bias, const chai_geom_t& g, float* y, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int C = (int)g.C, HW = (int)g.HW, total = (int)(g.N * g.C * g.HW);
    const bool vec = CHAI_VEC_OK(g) && aligned16(x) && aligned16(y);
    const int eg = ew_grid(vec ? total / 4 : total, g.num_sms);
#define L_(CL, VEC) k_affine_relu<CL, false, false, VEC><<<eg, EW, 0, s>>>(x, C, nullptr, C, nullptr, bias, y, C, total, C, HW)
    if (g.cl) { if (vec) L_(true, true);  else L_(true, false);  }
    else      { if (vec) L_(false, true); else L_(false, false); }
#undef L_
    return (int)cudaGetLastError();
}

int chai_bias_relu_bwd(const float* gy, const float* y, const chai_geom_t& g, float* ws,
                       float* dx, float* dbias, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int C = (int)g.C, HW = (int)g.HW, M = (int)(g.N * g.HW);
    // NHWC with dx stored: float4 reduction (the transformer FFN's first layer).
    const bool r4 = g.cl && dx && g.C % 4 == 0 && aligned16(gy) && aligned16(y) && aligned16(dx);
    const int P = r4 ? num_partials4(g) : num_partials(g);
    WS w(ws, g.C, P);
    const dim3 rb(TX, TY), rg = red_grid(g, P);
    // dx may be null: only the masked per-channel sum (bias gradient) is wanted.
    if (r4) {
        const dim3 g4((unsigned)cdiv(C, 4 * r4x(g)), (unsigned)P);
        if (r4x(g) == 16) k_relu_bwd_reduce4<16, false, false><<<g4, NT, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, M, P, dx, C, w.p0, nullptr, nullptr);
        else              k_relu_bwd_reduce4<32, false, false><<<g4, NT, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, M, P, dx, C, w.p0, nullptr, nullptr);
    } else if (dx) {
        if (g.cl) k_relu_bwd_reduce<true,  false, true><<<rg, rb, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, HW, M, P, dx, C, w.p0, nullptr);
        else      k_relu_bwd_reduce<false, false, true><<<rg, rb, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, HW, M, P, dx, C, w.p0, nullptr);
    } else {
        if (g.cl) k_relu_bwd_reduce<true,  false, false><<<rg, rb, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, HW, M, P, nullptr, C, w.p0, nullptr);
        else      k_relu_bwd_reduce<false, false, false><<<rg, rb, 0, s>>>(gy, C, y, C, nullptr, C, nullptr, C, HW, M, P, nullptr, C, w.p0, nullptr);
    }
    k_bwd_finalize<false><<<(unsigned)cdiv(C, 8), dim3(32, 8), 0, s>>>(
        w.p0, nullptr, C, P, (float)M, nullptr, nullptr, nullptr, dbias, nullptr, nullptr, nullptr);
    return (int)cudaGetLastError();
}

int chai_maxpool_fwd(const float* x, const float* bias, const chai_pool_t& p, float* y,
                     uint8_t* off, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool vec = p.C % 4 == 0 && aligned16(x) && aligned16(y);
    const int64_t n = p.N * p.OH * p.OW * p.C / (vec ? 4 : 1);
    const int eg = ew_grid(n, p.num_sms);
#define F_(B, V) k_maxpool_fwd<B, V><<<eg, EW, 0, s>>>(x, bias, (int)p.N, (int)p.H, (int)p.W, (int)p.C, (int)p.OH, (int)p.OW, p.k, p.s, p.p, y, off)
    if (bias) { if (vec) F_(true, true);  else F_(true, false);  }
    else      { if (vec) F_(false, true); else F_(false, false); }
#undef F_
    return (int)cudaGetLastError();
}

int chai_maxpool_bwd(const float* gy, const float* y_mask, const uint8_t* off, const chai_pool_t& p,
                     float* dx, bool accumulate, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const bool vec = p.C % 4 == 0 && aligned16(gy) && aligned16(y_mask) && aligned16(dx);
    const int64_t n = p.N * p.H * p.W * p.C / (vec ? 4 : 1);
    const int eg = ew_grid(n, p.num_sms);
#define B_(M, A, V) k_maxpool_bwd<M, A, V><<<eg, EW, 0, s>>>(gy, y_mask, off, (int)p.N, (int)p.H, (int)p.W, (int)p.C, (int)p.OH, (int)p.OW, p.k, p.s, p.p, dx)
#define B2_(M, A) { if (vec) B_(M, A, true); else B_(M, A, false); }
    if (y_mask) { if (accumulate) B2_(true, true)  else B2_(true, false)  }
    else        { if (accumulate) B2_(false, true) else B2_(false, false) }
#undef B2_
#undef B_
    return (int)cudaGetLastError();
}

// Residual add + LayerNorm (rows of length D, contiguous).

int chai_add_ln_bwd_blocks(int64_t R, int num_sms) {
    const int64_t b = cdiv(R, LN_WPB), cap = 4LL * (num_sms > 0 ? num_sms : 80);
    return (int)(b < cap ? (b > 0 ? b : 1) : cap);
}

bool chai_add_ln_supported(int64_t D) { return D > 0 && D % 4 == 0 && D <= 1024; }

int chai_add_ln_fwd(const float* x, const float* d, const float* bias, const float* gamma, const float* beta,
                    int64_t R, int64_t D, float eps, float* s, float* y, float* mean, float* rstd,
                    int num_sms, void* stream) {
    if (!chai_add_ln_supported(D)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int64_t nb = cdiv(R, LN_WPB), cap = 32LL * (num_sms > 0 ? num_sms : 80);
    const unsigned grid = (unsigned)(nb < cap ? nb : cap);
    const int nv = (int)cdiv(D, 128);
#define F_(NV) k_add_ln_fwd<NV><<<grid, LN_WPB * 32, 0, st>>>(x, d, bias, gamma, beta, (int)R, (int)D, eps, s, y, mean, rstd)
    switch (nv) { case 1: F_(1); break; case 2: F_(2); break; case 3: F_(3); break; case 4: F_(4); break;
                  case 5: F_(5); break; case 6: F_(6); break; case 7: F_(7); break; default: F_(8); break; }
#undef F_
    return (int)cudaGetLastError();
}

int chai_add_ln_bwd(const float* gy, const float* gs, const float* s, const float* gamma,
                    const float* mean, const float* rstd, int64_t R, int64_t D, float* gx, float* part,
                    float* dgamma, float* dbeta, float* dbias, int num_sms, void* stream) {
    if (!chai_add_ln_supported(D)) return (int)cudaErrorInvalidValue;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int nb = chai_add_ln_bwd_blocks(R, num_sms);
    const int nv = (int)cdiv(D, 128);
    const size_t sh = 3 * (size_t)D * sizeof(float);
#define B_(NV, G) k_add_ln_bwd<NV, G><<<nb, LN_WPB * 32, sh, st>>>(gy, gs, s, gamma, mean, rstd, (int)R, (int)D, gx, part)
#define B2_(NV) { if (gs) B_(NV, true); else B_(NV, false); }
    switch (nv) { case 1: B2_(1); break; case 2: B2_(2); break; case 3: B2_(3); break; case 4: B2_(4); break;
                  case 5: B2_(5); break; case 6: B2_(6); break; case 7: B2_(7); break; default: B2_(8); break; }
#undef B2_
#undef B_
    k_ln_colsum<<<(unsigned)cdiv(3 * D, 256), 256, 0, st>>>(part, nb, (int)D, dgamma, dbeta, dbias);
    return (int)cudaGetLastError();
}

int chai_avgpool2_fwd(const float* x, int64_t N, int64_t H, int64_t W, int64_t C, float* y,
                      int num_sms, void* stream) {
    if (H % 2 || W % 2 || C % 4 || !aligned16(x) || !aligned16(y)) return (int)cudaErrorInvalidValue;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_avgpool2_fwd<<<ew_grid(N * (H / 2) * (W / 2) * (C / 4), num_sms), EW, 0, s>>>(
        reinterpret_cast<const float4*>(x), (int)N, (int)H, (int)W, (int)(C / 4), reinterpret_cast<float4*>(y));
    return (int)cudaGetLastError();
}

int chai_avgpool2_bwd(const float* gy, int64_t N, int64_t H, int64_t W, int64_t C, float* dx,
                      int num_sms, void* stream) {
    if (H % 2 || W % 2 || C % 4 || !aligned16(gy) || !aligned16(dx)) return (int)cudaErrorInvalidValue;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_avgpool2_bwd<<<ew_grid(N * H * W * (C / 4), num_sms), EW, 0, s>>>(
        reinterpret_cast<const float4*>(gy), (int)N, (int)H, (int)W, (int)(C / 4), reinterpret_cast<float4*>(dx));
    return (int)cudaGetLastError();
}

// Column sums of three [M, N] row-major matrices (q/k/v bias gradients).

int chai_colsum3_partials(int64_t M, int64_t N, int num_sms) {
    const int64_t lx = N <= 64 ? 16 : 32, ly = NT / lx, gx = cdiv(N, 4 * lx);
    const int64_t target = 4LL * (num_sms > 0 ? num_sms : 80), cap = cdiv(M, ly * 4);
    int64_t P = target / (3 * gx);
    if (P > cap) P = cap;
    if (P < 1) P = 1;
    return (int)P;
}

int chai_colsum3(const float* a, const float* b, const float* c, int64_t M, int64_t N, float* part,
                 float* oa, float* ob, float* oc, int num_sms, void* stream) {
    if (N % 4 || !aligned16(a) || !aligned16(b) || !aligned16(c)) return (int)cudaErrorInvalidValue;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int P = chai_colsum3_partials(M, N, num_sms), lx = N <= 64 ? 16 : 32;
    const dim3 grid((unsigned)cdiv(N, 4 * lx), (unsigned)P, 3);
    const Ptr3 in{{a, b, c}};
    if (lx == 16) k_colsum3<16><<<grid, NT, 0, s>>>(in, (int)M, (int)N, P, part);
    else          k_colsum3<32><<<grid, NT, 0, s>>>(in, (int)M, (int)N, P, part);
    k_colsum3_fin<<<(unsigned)cdiv(3 * N, 256), 256, 0, s>>>(part, (int)N, P, OutPtr3{{oa, ob, oc}});
    return (int)cudaGetLastError();
}
