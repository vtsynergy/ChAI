// ChAI fused conv-net epilogue kernels.
//
// Training-capable fusions of the elementwise and reduction chains that follow
// a convolution (the patterns torch.compile/Inductor fuses in conv nets):
//   BN(train) + ReLU            y = relu(bn(x))
//   BN(train) + add + ReLU      y = relu(bn(x) + residual)
//   bias + ReLU                 y = relu(x + bias[c])     (conv bias folded out)
// Forward and backward are both fused (the ReLU mask is folded into the BN
// backward reductions). FP32, 4-D, NCHW or NHWC (channels_last) contiguous.
//
// Plain C++ header (no torch or CUDA includes), shared by bridge.cpp and the
// nvcc-built fused_ops.cu. Streams are passed as void* (cudaStream_t). Every
// launcher returns a cudaError_t as int (0 == success).
#pragma once
#include <cstdint>

struct chai_geom_t {
    int64_t N, C, HW;   // tensor is [N, C, H, W] with HW = H*W
    bool cl;            // true: NHWC (channels_last) storage, false: NCHW
    int num_sms;        // SM count of the current device (sizes the reduction grid)
};

// NHWC row strides (in floats) of each tensor an op touches; 0 = contiguous
// (row stride C). A stride > C lets the op read/write a channel window of a
// wider buffer in place (e.g. one branch's slice of a concatenated output).
// NCHW tensors must be contiguous (all zero).
//   x: BN input   y: output (fwd) / saved output (bwd)   r: residual input
//   g: upstream gradient   d: dx output   q: residual-gradient output
struct chai_ld_t { int64_t x = 0, y = 0, r = 0, g = 0, d = 0, q = 0, a = 0; };  // a: gadd (bn bwd)

// Max-pool geometry: NHWC contiguous input [N,H,W,C] -> output [N,OH,OW,C],
// square kernel k, stride s, padding p, dilation 1, floor mode. k*k <= 256.
struct chai_pool_t {
    int64_t N, H, W, C, OH, OW;
    int k, s, p;
    int num_sms;
};

// cudaProfilerStart/Stop (for nsys --capture-range=cudaProfilerApi).
int chai_cuda_profiler_start();
int chai_cuda_profiler_stop();

// Floats of scratch the caller must provide (at::empty on the same stream).
int64_t chai_fused_workspace_floats(const chai_geom_t& g);

// y = relu(gamma*(x-mean)*invstd + beta [+ residual]); batch stats; updates
// running_mean/var in place (momentum, unbiased var) when non-null. gamma/beta
// may be null (affine=false). save_mean/save_invstd: [C], kept for backward.
int chai_bn_relu_fwd(const float* x, const float* residual,
                     const float* gamma, const float* beta,
                     float* running_mean, float* running_var,
                     float momentum, float eps, const chai_geom_t& g,
                     float* ws, float* save_mean, float* save_invstd,
                     float* y, void* stream, const chai_ld_t& ld = chai_ld_t());

// Downsample residual-block tail: y = relu(bn(x) + bn_r(xr)), both batch norms
// in training mode (two statistics passes, one elementwise pass; bn_r(xr) is
// never stored). ws and ws_r are each chai_fused_workspace_floats(g) floats.
// Backward = chai_bn_relu_bwd for x (grad_res = the masked gradient g'), then
// chai_bn_relu_bwd(g', y, xr, ...) for xr.
int chai_bn2_add_relu_fwd(const float* x, const float* gamma, const float* beta,
                          float* running_mean, float* running_var,
                          const float* xr, const float* gamma_r, const float* beta_r,
                          float* running_mean_r, float* running_var_r,
                          float momentum, float eps, const chai_geom_t& g,
                          float* ws, float* ws_r, float* save_mean, float* save_invstd,
                          float* save_mean_r, float* save_invstd_r, float* y, void* stream);

// Backward of chai_bn_relu_fwd given upstream grad gy and the saved (x, y).
// grad_res (nullable) receives d(residual) = gy * [y > 0].
// dgamma/dbeta nullable (affine=false).
// gy2 (nullable): a second incoming gradient of y, added to gy. Needs grad_res.
int chai_bn_relu_bwd(const float* gy, const float* y, const float* x,
                     const float* gamma, const float* save_mean,
                     const float* save_invstd, const chai_geom_t& g,
                     float* ws, float* grad_res, float* dx,
                     float* dgamma, float* dbeta, void* stream,
                     const chai_ld_t& ld = chai_ld_t(),
                     const float* gy2 = nullptr, const float* gadd = nullptr);
// gadd (nullable, NHWC only, row stride ld.a): a second gradient of x from
// another consumer of x (DenseNet's concatenation), added into dx in the same pass.

// 2x2 / stride 2 average pool, NHWC contiguous [N,H,W,C] (H, W even) -> [N,H/2,W/2,C].
int chai_avgpool2_fwd(const float* x, int64_t N, int64_t H, int64_t W, int64_t C, float* y,
                      int num_sms, void* stream);
int chai_avgpool2_bwd(const float* gy, int64_t N, int64_t H, int64_t W, int64_t C, float* dx,
                      int num_sms, void* stream);

// y = relu(x + bias[c]).
int chai_bias_relu_fwd(const float* x, const float* bias, const chai_geom_t& g,
                       float* y, void* stream);

// dx = gy * [y > 0]; dbias[c] = sum over N,H,W of dx. dx may be null (then
// only the masked per-channel sum is computed).
int chai_bias_relu_bwd(const float* gy, const float* y, const chai_geom_t& g,
                       float* ws, float* dx, float* dbias, void* stream);

// Pre-LN transformer residual add + LayerNorm over the last dim D (rows of a
// contiguous [R, D] buffer): s = x + (d [+ bias]), y = LN(s) * gamma + beta.
// bias/gamma/beta may be null. mean/rstd: [R], kept for backward.
// Supported when D % 4 == 0, D <= 1024, 16-byte aligned pointers.
bool chai_add_ln_supported(int64_t D);
int chai_add_ln_fwd(const float* x, const float* d, const float* bias, const float* gamma,
                    const float* beta, int64_t R, int64_t D, float eps, float* s, float* y,
                    float* mean, float* rstd, int num_sms, void* stream);
// Blocks used by chai_add_ln_bwd (sizes its part workspace).
int chai_add_ln_bwd_blocks(int64_t R, int num_sms);

// Column sums of three row-major [M, N] matrices a, b, c into oa, ob, oc (N % 4
// == 0, 16-byte aligned). part: 3 * N * chai_colsum3_partials(M, N, sms) floats.
int chai_colsum3_partials(int64_t M, int64_t N, int num_sms);
int chai_colsum3(const float* a, const float* b, const float* c, int64_t M, int64_t N, float* part,
                 float* oa, float* ob, float* oc, int num_sms, void* stream);
// Backward of chai_add_ln_fwd: gx = [gs +] dLN(gy) (the gradient of x, of d and,
// summed over rows, of bias). dgamma/dbeta/dbias may be null. part: workspace of
// 3 * D * chai_add_ln_bwd_blocks(R, num_sms) floats.
int chai_add_ln_bwd(const float* gy, const float* gs, const float* s, const float* gamma,
                    const float* mean, const float* rstd, int64_t R, int64_t D, float* gx,
                    float* part, float* dgamma, float* dbeta, float* dbias, int num_sms, void* stream);

// y = maxpool(x) (bias == null) or y = relu(maxpool(x + bias[c])) (the
// epilogue of a bias-free convolution). off receives the argmax as a 1-byte
// offset inside the window (kh*k + kw). NHWC contiguous only.
int chai_maxpool_fwd(const float* x, const float* bias, const chai_pool_t& p,
                     float* y, uint8_t* off, void* stream);

// dx = gather of gy through the stored argmax offsets. y_mask (nullable): pass
// gradient only where the pooled output is > 0 (ReLU folded into the pool).
// accumulate: dx += result instead of dx = result.
int chai_maxpool_bwd(const float* gy, const float* y_mask, const uint8_t* off,
                     const chai_pool_t& p, float* dx, bool accumulate, void* stream);
