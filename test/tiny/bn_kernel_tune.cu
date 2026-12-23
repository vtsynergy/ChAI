// Standalone tuning bench for the NHWC BN reduction kernels of fused_ops.cu at
// ResNet-50 (CIFAR, batch 128) shapes. Times the baseline kernels (U=1, pivot
// taken inside the loop) against row-unrolled (U=2/4/8) and float4 variants and
// different grid sizes, weighted by how often each shape occurs in one training
// step. ONLY_F4=1 skips the unrolled scalar variants.
//   nvcc -O3 -std=c++17 -arch=sm_80 bn_kernel_tune.cu -o bn_kernel_tune && ./bn_kernel_tune
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

constexpr int TX = 32, TY = 16, NT = TX * TY;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

struct Stat { float n, mean, m2; };
__device__ __forceinline__ Stat stat_comb(const Stat& a, const Stat& b) {
    if (b.n == 0.f) return a;
    if (a.n == 0.f) return b;
    const float n = a.n + b.n, d = b.mean - a.mean, wb = b.n / n;
    return {n, a.mean + d * wb, a.m2 + b.m2 + d * d * a.n * wb};
}
struct Sum2 { float a, b; };
__device__ __forceinline__ Sum2 sum_comb(const Sum2& x, const Sum2& y) { return {x.a + y.a, x.b + y.b}; }

template <typename T, typename Comb>
__device__ __forceinline__ T block_reduce_cl(T v, Comb comb) {
    __shared__ __align__(16) unsigned char raw[NT * sizeof(T)];
    T* sh = reinterpret_cast<T*>(raw);
    const int tx = threadIdx.x, ty = threadIdx.y;
    sh[ty * TX + tx] = v;
    __syncthreads();
    for (int off = TY / 2; off > 0; off >>= 1) {
        if (ty < off) sh[ty * TX + tx] = comb(sh[ty * TX + tx], sh[(ty + off) * TX + tx]);
        __syncthreads();
    }
    return sh[tx];
}

template <int U, typename F>
__device__ __forceinline__ void visit_cl(int C, int M, F f) {
    const int c = blockIdx.x * TX + threadIdx.x;
    if (c >= C) return;
    const int st = gridDim.y * TY;
    int m = blockIdx.y * TY + threadIdx.y;
    if (U > 1) {
        for (; m + (U - 1) * st < M; m += U * st) {
#pragma unroll
            for (int u = 0; u < U; ++u) f(m + u * st, c);
        }
    }
    for (; m < M; m += st) f(m, c);
}

// Baseline kernel, labelled "current" in the output: branches on the first element inside the loop.
__global__ void k_stats_v0(const float* __restrict__ x, int C, int M, int P,
                           float* pn, float* pmean, float* pm2) {
    float pivot = 0.f, s1 = 0.f, s2 = 0.f, cnt = 0.f;
    bool first = true;
    visit_cl<1>(C, M, [&](int m, int c) {
        const float v = x[m * C + c];
        if (first) { pivot = v; first = false; }
        const float d = v - pivot;
        s1 += d; s2 = fmaf(d, d, s2); cnt += 1.f;
    });
    Stat st{cnt, 0.f, 0.f};
    if (cnt > 0.f) { st.mean = pivot + s1 / cnt; st.m2 = fmaxf(s2 - s1 * s1 / cnt, 0.f); }
    st = block_reduce_cl(st, stat_comb);
    const int c = blockIdx.x * TX + threadIdx.x;
    if (c < C && threadIdx.y == 0) { const int o = c * P + blockIdx.y; pn[o] = st.n; pmean[o] = st.mean; pm2[o] = st.m2; }
}

// Pivot loaded before the loop, rows unrolled by U (U independent loads in flight).
template <int U>
__global__ void k_stats_u(const float* __restrict__ x, int C, int M, int P,
                          float* pn, float* pmean, float* pm2) {
    const int c0 = blockIdx.x * TX + threadIdx.x, m0 = blockIdx.y * TY + threadIdx.y;
    const float pivot = (c0 < C && m0 < M) ? x[m0 * C + c0] : 0.f;
    float s1 = 0.f, s2 = 0.f, cnt = 0.f;
    visit_cl<U>(C, M, [&](int m, int c) {
        const float d = x[m * C + c] - pivot;
        s1 += d; s2 = fmaf(d, d, s2); cnt += 1.f;
    });
    Stat st{cnt, 0.f, 0.f};
    if (cnt > 0.f) { st.mean = pivot + s1 / cnt; st.m2 = fmaxf(s2 - s1 * s1 / cnt, 0.f); }
    st = block_reduce_cl(st, stat_comb);
    if (c0 < C && threadIdx.y == 0) { const int o = c0 * P + blockIdx.y; pn[o] = st.n; pmean[o] = st.mean; pm2[o] = st.m2; }
}

template <int U, bool WRITE_GP, bool GY2>
__global__ void k_bwd_red(const float* __restrict__ gy, const float* __restrict__ y, const float* __restrict__ x,
                          const float* __restrict__ mean, int C, int M, int P, float* __restrict__ gp,
                          float* __restrict__ pa, float* __restrict__ pb, const float* __restrict__ gy2) {
    const int c0 = blockIdx.x * TX + threadIdx.x;
    const float mu = c0 < C ? mean[c0] : 0.f;
    float sa = 0.f, sb = 0.f;
    visit_cl<U>(C, M, [&](int m, int c) {
        const int i = m * C + c;
        const float g = y[i] <= 0.f ? 0.f : (GY2 ? gy[i] + gy2[i] : gy[i]);
        if (WRITE_GP) gp[i] = g;
        sa += g;
        sb = fmaf(g, x[i] - mu, sb);
    });
    const Sum2 s = block_reduce_cl(Sum2{sa, sb}, sum_comb);
    if (c0 < C && threadIdx.y == 0) { const int o = c0 * P + blockIdx.y; pa[o] = s.a; pb[o] = s.b; }
}

// float4 over channels: each thread owns 4 consecutive channels; LX threads
// span one row tile of 4*LX channels, LY = NT/LX row lanes. 1-D block of NT.
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float g4(const float4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }

template <int LX, typename T, typename Comb, typename Out>
__device__ __forceinline__ void block_reduce4(const T (&v)[4], Comb comb, Out out) {
    constexpr int LY = NT / LX;
    __shared__ __align__(16) unsigned char raw[NT * sizeof(T)];
    T* sh = reinterpret_cast<T*>(raw);
    const int tx = threadIdx.x % LX, ty = threadIdx.x / LX;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sh[ty * LX + tx] = v[j];
        __syncthreads();
        for (int off = LY / 2; off > 0; off >>= 1) {
            if (ty < off) sh[ty * LX + tx] = comb(sh[ty * LX + tx], sh[(ty + off) * LX + tx]);
            __syncthreads();
        }
        if (ty == 0) out(j, sh[tx]);
        __syncthreads();
    }
}

template <int LX, int U, typename F>
__device__ __forceinline__ void visit4(int C, int M, int m0, F f) {
    constexpr int LY = NT / LX;
    const int c = (blockIdx.x * LX + threadIdx.x % LX) * 4;
    if (c >= C) return;
    const int st = gridDim.y * LY;
    int m = m0;
    if (U > 1) {
        for (; m + (U - 1) * st < M; m += U * st) {
#pragma unroll
            for (int u = 0; u < U; ++u) f(m + u * st, c);
        }
    }
    for (; m < M; m += st) f(m, c);
}

template <int LX, int U>
__global__ void k_stats_v4(const float* __restrict__ x, int C, int M, int P,
                           float* pn, float* pmean, float* pm2) {
    constexpr int LY = NT / LX;
    const int c0 = (blockIdx.x * LX + threadIdx.x % LX) * 4, m0 = blockIdx.y * LY + threadIdx.x / LX;
    const float4 pv = (c0 < C && m0 < M) ? ld4(x + (long)m0 * C + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
    float s1[4] = {0.f, 0.f, 0.f, 0.f}, s2[4] = {0.f, 0.f, 0.f, 0.f}, cnt = 0.f;
    visit4<LX, U>(C, M, m0, [&](int m, int c) {
        const float4 v = ld4(x + (long)m * C + c);
        const float d0 = v.x - pv.x, d1 = v.y - pv.y, d2 = v.z - pv.z, d3 = v.w - pv.w;
        s1[0] += d0; s1[1] += d1; s1[2] += d2; s1[3] += d3;
        s2[0] = fmaf(d0, d0, s2[0]); s2[1] = fmaf(d1, d1, s2[1]); s2[2] = fmaf(d2, d2, s2[2]); s2[3] = fmaf(d3, d3, s2[3]);
        cnt += 1.f;
    });
    Stat st[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        st[j] = Stat{cnt, 0.f, 0.f};
        if (cnt > 0.f) { st[j].mean = g4(pv, j) + s1[j] / cnt; st[j].m2 = fmaxf(s2[j] - s1[j] * s1[j] / cnt, 0.f); }
    }
    block_reduce4<LX>(st, stat_comb, [&](int j, const Stat& r) {
        if (c0 < C) { const int o = (c0 + j) * P + blockIdx.y; pn[o] = r.n; pmean[o] = r.mean; pm2[o] = r.m2; }
    });
}

template <int LX, int U, bool WRITE_GP, bool GY2>
__global__ void k_bwd_red_v4(const float* __restrict__ gy, const float* __restrict__ y, const float* __restrict__ x,
                             const float* __restrict__ mean, int C, int M, int P, float* __restrict__ gp,
                             float* __restrict__ pa, float* __restrict__ pb, const float* __restrict__ gy2) {
    constexpr int LY = NT / LX;
    const int c0 = (blockIdx.x * LX + threadIdx.x % LX) * 4, m0 = blockIdx.y * LY + threadIdx.x / LX;
    const float4 mu = c0 < C ? ld4(mean + c0) : make_float4(0.f, 0.f, 0.f, 0.f);
    float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f};
    visit4<LX, U>(C, M, m0, [&](int m, int c) {
        const long i = (long)m * C + c;
        const float4 yv = ld4(y + i), gv = ld4(gy + i), xv = ld4(x + i);
        float4 g2 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (GY2) g2 = ld4(gy2 + i);
        float g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) g[j] = g4(yv, j) <= 0.f ? 0.f : (GY2 ? g4(gv, j) + g4(g2, j) : g4(gv, j));
        if (WRITE_GP) *reinterpret_cast<float4*>(gp + i) = make_float4(g[0], g[1], g[2], g[3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) { sa[j] += g[j]; sb[j] = fmaf(g[j], g4(xv, j) - g4(mu, j), sb[j]); }
    });
    Sum2 s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = Sum2{sa[j], sb[j]};
    block_reduce4<LX>(s, sum_comb, [&](int j, const Sum2& r) {
        if (c0 < C) { const int o = (c0 + j) * P + blockIdx.y; pa[o] = r.a; pb[o] = r.b; }
    });
}

inline long cdiv(long a, long b) { return (a + b - 1) / b; }
int partials4(long C, long M, int sms, int LX, int mult, int rpt) {
    const long LY = NT / LX;
    long gx = cdiv(C, 4L * LX), target = (long)mult * sms, cap = cdiv(M, LY * rpt);
    long P = target / gx; if (P > cap) P = cap; if (P < 1) P = 1; return (int)P;
}
// mult = target resident blocks per SM, rpt = min rows per thread (cap)
int partials(long C, long M, int sms, int mult, int rpt) {
    long gx = cdiv(C, TX), target = (long)mult * sms, cap = cdiv(M, TY * rpt);
    long P = target / gx; if (P > cap) P = cap; if (P < 1) P = 1; return (int)P;
}

struct Shape { int C, M, count, gy2count, plaincount; };

int main() {
    int dev = 0; cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
    const int sms = pr.multiProcessorCount;
    printf("# %s, %d SMs\n", pr.name, sms);
    // (C, M=N*H*W, #BN layers, #bwd reductions with gy2+write_gp, #plain bwd reductions)
    std::vector<Shape> shapes = {
        {64, 131072, 7, 1, 6},   {256, 131072, 4, 2, 1}, {128, 131072, 1, 0, 1},
        {128, 32768, 7, 0, 7},   {512, 32768, 5, 4, 1},  {256, 32768, 1, 0, 1},
        {256, 8192, 11, 0, 11},  {1024, 8192, 7, 6, 1},  {512, 8192, 1, 0, 1},
        {512, 2048, 5, 0, 5},    {2048, 2048, 4, 2, 2},
    };
    const long maxN = 256L * 131072;
    float *x, *gy, *gy2, *y, *gp, *ws, *mean;
    CK(cudaMalloc(&x, maxN * 4)); CK(cudaMalloc(&gy, maxN * 4)); CK(cudaMalloc(&gy2, maxN * 4));
    CK(cudaMalloc(&y, maxN * 4)); CK(cudaMalloc(&gp, maxN * 4)); CK(cudaMalloc(&ws, 64L << 20)); CK(cudaMalloc(&mean, 1 << 16));
    std::vector<float> h(maxN);
    for (long i = 0; i < maxN; ++i) h[i] = (float)((i * 2654435761u) % 1000) / 500.f - 1.f;
    CK(cudaMemcpy(x, h.data(), maxN * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gy, h.data(), maxN * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gy2, h.data(), maxN * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(y, h.data(), maxN * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(mean, 0, 1 << 16));
    float* flush; const long FL = 256L << 20; CK(cudaMalloc(&flush, FL));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    auto timeit = [&](auto launch) {
        const int R = 30; float tot = 0.f;
        for (int r = 0; r < R + 3; ++r) {
            CK(cudaMemsetAsync(flush, r, FL));            // evict L2 (40-50 MB) between reps
            CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 3) tot += ms;
        }
        CK(cudaGetLastError());
        return tot / R * 1000.f;  // us
    };

    struct Var { const char* name; int kind; int U; int mult; int rpt; };
    // kind 0: stats, 1: bwd gy2+gp, 2: bwd plain
    std::vector<Var> vars = {
        {"stats v0 (current)", 0, 0, 4, 8}, {"stats U1", 0, 1, 4, 8}, {"stats U2", 0, 2, 4, 8},
        {"stats U4", 0, 4, 4, 8}, {"stats U8", 0, 8, 4, 8}, {"stats U4 rpt16", 0, 4, 4, 16},
        {"stats U4 rpt32", 0, 4, 4, 32}, {"stats U8 rpt32", 0, 8, 4, 32}, {"stats U4 mult2", 0, 4, 2, 8},
        {"bwd gy2 U1 (current)", 1, 1, 4, 8}, {"bwd gy2 U2", 1, 2, 4, 8}, {"bwd gy2 U4", 1, 4, 4, 8},
        {"bwd gy2 U4 rpt16", 1, 4, 4, 16}, {"bwd gy2 U4 rpt32", 1, 4, 4, 32},
        {"bwd plain U1 (current)", 2, 1, 4, 8}, {"bwd plain U2", 2, 2, 4, 8}, {"bwd plain U4", 2, 4, 4, 8},
        {"bwd plain U4 rpt16", 2, 4, 4, 16}, {"bwd plain U4 rpt32", 2, 4, 4, 32},
        {"stats f4 U1", 3, 1, 4, 4}, {"stats f4 U2", 3, 2, 4, 4}, {"stats f4 U4", 3, 4, 4, 4},
        {"stats f4 U2 rpt8", 3, 2, 4, 8}, {"stats f4 U2 mult8", 3, 2, 8, 4},
        {"bwd gy2 f4 U1", 4, 1, 4, 4}, {"bwd gy2 f4 U2", 4, 2, 4, 4}, {"bwd gy2 f4 U1 rpt8", 4, 1, 4, 8},
        {"bwd plain f4 U1", 5, 1, 4, 4}, {"bwd plain f4 U2", 5, 2, 4, 4}, {"bwd plain f4 U1 rpt8", 5, 1, 4, 8},
    };
    printf("%-24s", "variant");
    for (auto& s : shapes) printf(" %5dx%-6d", s.C, s.M);
    printf("  weighted_ms\n");
    for (auto& v : vars) {
        if (getenv("ONLY_F4") && v.kind < 3 && v.U != 1 && v.U != 0) continue;
        printf("%-24s", v.name);
        double wsum = 0;
        for (auto& s : shapes) {
            const int k3 = v.kind % 3;
            const int cnt = k3 == 0 ? s.count : k3 == 1 ? s.gy2count : s.plaincount;
            const int LX = s.C <= 64 ? 16 : 32;
            const int P = v.kind < 3 ? partials(s.C, s.M, sms, v.mult, v.rpt) : partials4(s.C, s.M, sms, LX, v.mult, v.rpt);
            dim3 g((unsigned)cdiv(s.C, TX), (unsigned)P), b(TX, TY);
            dim3 g4d((unsigned)cdiv(s.C, 4L * LX), (unsigned)P), b4(NT);
#define S4(U) { if (LX == 16) k_stats_v4<16, U><<<g4d, b4>>>(x, s.C, s.M, P, p0, p1, p2); else k_stats_v4<32, U><<<g4d, b4>>>(x, s.C, s.M, P, p0, p1, p2); }
#define B4(U, W, G) { if (LX == 16) k_bwd_red_v4<16, U, W, G><<<g4d, b4>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); else k_bwd_red_v4<32, U, W, G><<<g4d, b4>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); }
            float *p0 = ws, *p1 = ws + (1 << 20), *p2 = ws + (2 << 20);
            float us = 0;
            if (v.kind == 0) {
                us = timeit([&] {
                    switch (v.U) {
                        case 0: k_stats_v0<<<g, b>>>(x, s.C, s.M, P, p0, p1, p2); break;
                        case 1: k_stats_u<1><<<g, b>>>(x, s.C, s.M, P, p0, p1, p2); break;
                        case 2: k_stats_u<2><<<g, b>>>(x, s.C, s.M, P, p0, p1, p2); break;
                        case 4: k_stats_u<4><<<g, b>>>(x, s.C, s.M, P, p0, p1, p2); break;
                        case 8: k_stats_u<8><<<g, b>>>(x, s.C, s.M, P, p0, p1, p2); break;
                    }
                });
            } else if (v.kind == 1) {
                us = timeit([&] {
                    switch (v.U) {
                        case 1: k_bwd_red<1, true, true><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                        case 2: k_bwd_red<2, true, true><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                        case 4: k_bwd_red<4, true, true><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                    }
                });
            } else if (v.kind == 3) {
                us = timeit([&] { switch (v.U) { case 1: S4(1); break; case 2: S4(2); break; case 4: S4(4); break; } });
            } else if (v.kind == 4) {
                us = timeit([&] { switch (v.U) { case 1: B4(1, true, true); break; case 2: B4(2, true, true); break; } });
            } else if (v.kind == 5) {
                us = timeit([&] { switch (v.U) { case 1: B4(1, false, false); break; case 2: B4(2, false, false); break; } });
            } else {
                us = timeit([&] {
                    switch (v.U) {
                        case 1: k_bwd_red<1, false, false><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                        case 2: k_bwd_red<2, false, false><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                        case 4: k_bwd_red<4, false, false><<<g, b>>>(gy, y, x, mean, s.C, s.M, P, gp, p0, p1, gy2); break;
                    }
                });
            }
            printf(" %12.1f", us);
            wsum += us * cnt;
        }
        printf("  %9.3f\n", wsum / 1000.0);
    }
    return 0;
}
