#ifndef BRIDGE_H
#define BRIDGE_H

#include <stdio.h>

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define proto_bridge_simple(Name) \
    bridge_tensor_t Name(bridge_tensor_t input)

typedef float float32_t;
typedef double float64_t;
typedef char bool_t;

void debug_cpu_only_mode(bool_t mode);

// Device API. Device IDs are integers so the C ABI stays portable:
// 0 = CPU, 1 = CUDA:0, 2 = CUDA:1, ... A device_id of -1 in any setter means
// "use current default device". The default device is CPU; opt in to CUDA via
// bridge_set_default_device. Multi-GPU is per-tensor via bridge_tensor_to_device.

int32_t bridge_num_cuda_devices(void);
void    bridge_set_default_device(int32_t device_id);
int32_t bridge_get_default_device(void);
void    bridge_cuda_sync(int32_t device_id);

// Thread-local device override. Each OS thread or Chapel task can set its own
// current device, where new tensors are allocated. When unset, the process-wide
// default applies. This gives single-process multi-GPU data parallelism via
// `coforall gpuId in 0..<N do useThreadGPU(gpuId)`.
void    bridge_set_thread_device(int32_t device_id);
void    bridge_clear_thread_device(void);
int32_t bridge_get_thread_device(void);     // -1 if unset
int32_t bridge_get_current_device(void);    // thread-local if set, else default

// CUDA Graphs capture/replay. Amortizes kernel-launch overhead across many
// replays of a captured sequence. Usage:
//   1. bridge_cuda_graph_create -> opaque handle
//   2. Warmup: run the workload a few times so allocator + Adam state settle
//   3. bridge_cuda_graph_capture_begin
//   4. Run workload exactly once (kernels are recorded, not executed yet)
//   5. bridge_cuda_graph_capture_end
//   6. bridge_cuda_graph_replay N times for timing
//   7. bridge_cuda_graph_destroy
typedef struct bridge_cuda_graph_t {
    void* impl;
} bridge_cuda_graph_t;

bridge_cuda_graph_t bridge_cuda_graph_create(void);
void                bridge_cuda_graph_destroy(bridge_cuda_graph_t g);
void                bridge_cuda_graph_capture_begin(bridge_cuda_graph_t g);
void                bridge_cuda_graph_capture_begin_mode(bridge_cuda_graph_t g, int32_t mode); // 1 = thread-local
void                bridge_cuda_graph_capture_end(bridge_cuda_graph_t g);
void                bridge_cuda_graph_replay(bridge_cuda_graph_t g);

// Per-task CUDA stream push/pop for single-locale parallelism. push returns an
// opaque owned stream-guard handle (null on CPU or no CUDA); pop restores the
// previous stream and frees it. Must run on the same thread with no yield in
// between, which a ChAI training step satisfies.
void* bridge_stream_push_from_pool(void);
void  bridge_stream_pop(void* g);

// Bounded stream pool: task `idx` shares one of `num_streams` streams.
void* bridge_stream_push_indexed(int32_t idx, int32_t num_streams);

// Thread-local autograd grad-mode toggle (for no_grad inference).
void   bridge_set_grad_enabled(bool_t enabled);
bool_t bridge_is_grad_enabled(void);

// CUDA caching-allocator peak bytes (allocated / reserved) for profiling.
void bridge_cuda_memory_stats(int64_t* alloc_peak, int64_t* reserved_peak);

// bridge_tensor_t is a thin handle to a heap-allocated at::Tensor*. Every
// non-NULL impl must be freed via free_bridge_tensor exactly once. Inputs and
// outputs of ops are both owned by the caller.
typedef struct bridge_tensor_t {
    void* impl;
    bool_t was_freed;
} bridge_tensor_t;

void free_bridge_tensor(bridge_tensor_t bt);

// Per-tensor device introspection / movement.
int32_t          bridge_tensor_device(bridge_tensor_t bt);
bridge_tensor_t  bridge_tensor_to_device(bridge_tensor_t bt, int32_t device_id);

// Construct an at::Tensor from a Chapel-owned buffer. The tensor is a view over
// the buffer (no data copy). The Chapel buffer must outlive the tensor, or the
// caller must materialize via bridge_tensor_copy_out before releasing it.
// If requires_grad is true, the tensor is a leaf with autograd tracking enabled.
bridge_tensor_t bridge_from_blob(
    const float32_t* data,
    const uint32_t* sizes,
    uint32_t dim,
    bool_t requires_grad
);

// Shape introspection on a tensor handle.
uint32_t bridge_tensor_dim(bridge_tensor_t bt);
void bridge_tensor_sizes(bridge_tensor_t bt, uint32_t* out_sizes);

// Materialize tensor data into a Chapel-owned contiguous float32 buffer.
// Forces .contiguous().to(CPU, float32) before copying. dst must be sized to
// numel * sizeof(float32).
void bridge_tensor_copy_out(bridge_tensor_t bt, float32_t* dst);

typedef struct bridge_pt_model_t {
    void* pt_module;
} bridge_pt_model_t;

void free_model(bridge_pt_model_t m);

typedef struct test_struct_t {
    int* field;
} test_struct_t;


void hello_world(void);

typedef struct nil_scalar_tensor_t {
    float scalar;
    bridge_tensor_t tensor;
    bool_t is_nil;
    bool_t is_scalar;
    bool_t is_tensor;
} nil_scalar_tensor_t;

float* unsafe(const float* arr);
bridge_tensor_t load_tensor_from_file(const uint8_t* file_path);
bridge_tensor_t load_tensor_dict_from_file(const uint8_t* file_path,const uint8_t* tensor_key);
bridge_tensor_t load_run_model(const uint8_t* model_path, bridge_tensor_t input);

bridge_pt_model_t load_model(const uint8_t* model_path);

bool_t accelerator_available(void);

bridge_tensor_t model_forward(bridge_pt_model_t model, bridge_tensor_t input);
bridge_tensor_t model_forward_style_transfer(bridge_pt_model_t model, bridge_tensor_t input);

bridge_tensor_t resize(bridge_tensor_t input,int height,int width);
bridge_tensor_t imagenet_normalize(bridge_tensor_t input);


bridge_tensor_t add_two_arrays(bridge_tensor_t a, bridge_tensor_t b);

// bridge_tensor_t capture_webcam_bridge(int cam_index);

int baz(void);

void wrHello(void);

void wrHelloTorch(void);

float sumArray(float* arr, int* sizes, int dim);

void increment(float* arr, int* sizes, int dim, float* output);
bridge_tensor_t increment2(float* arr, int* sizes, int dim);
bridge_tensor_t increment3(bridge_tensor_t arr);

bridge_tensor_t convolve2d(
    bridge_tensor_t input,
    bridge_tensor_t kernel,
    bridge_tensor_t bias,
    int stride,
    int padding
);

bridge_tensor_t conv2d(
    bridge_tensor_t input,
    bridge_tensor_t kernel,
    bridge_tensor_t bias,
    int stride,
    int padding
);

bridge_tensor_t matmul(bridge_tensor_t a, bridge_tensor_t b);

bridge_tensor_t max_pool2d(
    bridge_tensor_t input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);

void split_loop(int64_t idx, int64_t n);
void split_loop_filler(int64_t n,int64_t* ret);


// bridge_tensor_t conv2d(
//     bridge_tensor_t input,
//     bridge_tensor_t kernel,
//     nil_scalar_tensor_t bias,
//     nil_scalar_tensor_t stride,
//     nil_scalar_tensor_t padding
// );

proto_bridge_simple(gelu);

proto_bridge_simple(logsigmoid);

proto_bridge_simple(mish);

proto_bridge_simple(relu);

proto_bridge_simple(relu6);

proto_bridge_simple(selu);

proto_bridge_simple(silu);

proto_bridge_simple(softsign);

proto_bridge_simple(tanhshrink);


bridge_tensor_t rrelu(bridge_tensor_t input, float lower, float upper, bool training);

bridge_tensor_t hardshrink(bridge_tensor_t input, float lambda);

bridge_tensor_t hardtanh(bridge_tensor_t input, float min_val, float max_val);

bridge_tensor_t elu(bridge_tensor_t input, float alpha);

bridge_tensor_t softplus(bridge_tensor_t input, float beta, float threhsold);

bridge_tensor_t threshold(bridge_tensor_t input, float threshold, float value);

bridge_tensor_t celu(bridge_tensor_t input, float alpha);

bridge_tensor_t leaky_relu(bridge_tensor_t input, float negative_slope);

bridge_tensor_t softshrink(bridge_tensor_t input, float lambda);

#ifdef __cplusplus
bridge_tensor_t softmax(bridge_tensor_t input, std::int64_t dim);
#else
bridge_tensor_t softmax(bridge_tensor_t input, int64_t dim);
#endif

#ifdef __cplusplus
bridge_tensor_t softmin(bridge_tensor_t input, std::int64_t dim);
#else
bridge_tensor_t softmin(bridge_tensor_t input, int64_t dim);
#endif

bridge_tensor_t dropout(bridge_tensor_t input, double p, bool training);

bridge_tensor_t alpha_dropout(bridge_tensor_t input, double p, bool training);

bridge_tensor_t feature_alpha_dropout(bridge_tensor_t input, double p, bool training);

bridge_tensor_t dropout2d(bridge_tensor_t input, double p, bool training);

bridge_tensor_t dropout3d(bridge_tensor_t input, double p, bool training);

// Transformer primitives, shape ops, reductions, elementwise, and
// autograd-friendly construction. All ops return owned at::Tensor handles;
// callers must free via free_bridge_tensor.

// Index tensor constructor for embedding lookup. Indices are int64.
bridge_tensor_t bridge_from_blob_int64(
    const int64_t* data,
    const uint32_t* sizes,
    uint32_t dim
);

// Embedding lookup: weight is [V, D], indices is int64 of any shape S.
// Output has shape S++[D]. padding_idx<0 disables padding.
bridge_tensor_t bridge_embedding(
    bridge_tensor_t weight,
    bridge_tensor_t indices,
    int64_t padding_idx
);

// LayerNorm. normalized_shape applies to the last `normalized_dim` dims of input.
// weight/bias can have impl=NULL for unweighted.
bridge_tensor_t bridge_layer_norm(
    bridge_tensor_t input,
    const uint32_t* normalized_shape,
    uint32_t normalized_dim,
    bridge_tensor_t weight,   // may be impl=NULL
    bridge_tensor_t bias,     // may be impl=NULL
    double eps
);

// Shape ops
bridge_tensor_t bridge_transpose(bridge_tensor_t input, int64_t dim0, int64_t dim1);
bridge_tensor_t bridge_permute(bridge_tensor_t input, const int64_t* dims, uint32_t ndims);
bridge_tensor_t bridge_reshape(bridge_tensor_t input, const int64_t* sizes, uint32_t ndims);
bridge_tensor_t bridge_view(bridge_tensor_t input, const int64_t* sizes, uint32_t ndims);
bridge_tensor_t bridge_slice(bridge_tensor_t input, int64_t dim, int64_t start, int64_t end, int64_t step);
bridge_tensor_t bridge_unsqueeze(bridge_tensor_t input, int64_t dim);
bridge_tensor_t bridge_squeeze(bridge_tensor_t input, int64_t dim);
bridge_tensor_t bridge_contiguous(bridge_tensor_t input);

// Reductions along a dim
bridge_tensor_t bridge_sum_dim(bridge_tensor_t input, int64_t dim, bool keepdim);
bridge_tensor_t bridge_mean_dim(bridge_tensor_t input, int64_t dim, bool keepdim);
bridge_tensor_t bridge_var_dim(bridge_tensor_t input, int64_t dim, bool unbiased, bool keepdim);
bridge_tensor_t bridge_sum_all(bridge_tensor_t input);
bridge_tensor_t bridge_mean_all(bridge_tensor_t input);

// Elementwise binary
bridge_tensor_t bridge_mul(bridge_tensor_t a, bridge_tensor_t b);
bridge_tensor_t bridge_div(bridge_tensor_t a, bridge_tensor_t b);
bridge_tensor_t bridge_sub(bridge_tensor_t a, bridge_tensor_t b);
// bridge_add already exists as add_two_arrays

// Elementwise scalar
bridge_tensor_t bridge_mul_scalar(bridge_tensor_t a, double s);
bridge_tensor_t bridge_add_scalar(bridge_tensor_t a, double s);
bridge_tensor_t bridge_div_scalar(bridge_tensor_t a, double s);
bridge_tensor_t bridge_pow_scalar(bridge_tensor_t a, double s);

// Elementwise unary math
bridge_tensor_t bridge_exp(bridge_tensor_t a);
bridge_tensor_t bridge_log(bridge_tensor_t a);
bridge_tensor_t bridge_sqrt(bridge_tensor_t a);
bridge_tensor_t bridge_neg(bridge_tensor_t a);

// Linear: out = x @ W^T + b. weight is [out_features, in_features], bias is [out_features] or NULL.
bridge_tensor_t bridge_linear(
    bridge_tensor_t input,
    bridge_tensor_t weight,
    bridge_tensor_t bias   // may be impl=NULL
);

// Scaled dot product attention (Q, K, V same dtype/device).
// Q/K/V shape: [..., L, E] (L=seq, E=embed dim per head).
// attn_mask may be impl=NULL.
bridge_tensor_t bridge_scaled_dot_product_attention(
    bridge_tensor_t query,
    bridge_tensor_t key,
    bridge_tensor_t value,
    bridge_tensor_t attn_mask,  // may be impl=NULL
    double dropout_p,
    bool is_causal
);

// Autograd, optimizer, and loss.

void bridge_set_requires_grad(bridge_tensor_t bt, bool_t requires_grad);
bool_t bridge_requires_grad(bridge_tensor_t bt);

// Runs .backward() on a scalar loss tensor. Gradients accumulate on the
// requires_grad=true leaves reachable from loss. Pass retain_graph=true to
// run backward again on the same graph.
void bridge_backward(bridge_tensor_t loss, bool_t retain_graph);

// Returns a fresh handle wrapping the .grad of bt. If no grad has been computed
// (e.g., leaf with requires_grad=false, or backward never called), returns a
// handle with impl=NULL.
bridge_tensor_t bridge_get_grad(bridge_tensor_t bt);

// In-place zero of bt.grad (no-op if grad is undefined).
void bridge_zero_grad(bridge_tensor_t bt);

// In-place detach: removes bt from the autograd graph (sets requires_grad=false
// and clears grad_fn). Returns a new handle for chaining.
bridge_tensor_t bridge_detach(bridge_tensor_t bt);

// Optimizer handles. Opaque void* to a torch::optim::Optimizer subclass.
typedef struct bridge_optimizer_t {
    void* impl;
} bridge_optimizer_t;

void free_optimizer(bridge_optimizer_t opt);

// Construct Adam. params is an array of num_params handles, each must have
// requires_grad=true. The optimizer copies references to the underlying
// at::Tensors (refcount-shared), so subsequent .step() updates them in place
// and Chapel sees the changes.
bridge_optimizer_t bridge_adam_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay
);

bridge_optimizer_t bridge_sgd_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double momentum,
    double dampening,
    double weight_decay,
    bool_t nesterov
);

void bridge_optimizer_step(bridge_optimizer_t opt);
void bridge_optimizer_zero_grad(bridge_optimizer_t opt);

// Fused (multi-tensor) Adam. Unlike bridge_adam_create (which wraps the
// per-tensor C++ torch::optim::Adam, one kernel-set per parameter), this owns a
// hand-rolled optimizer whose step() issues a single at::_fused_adam_ call over
// all parameters at once, numerically identical to torch.optim.Adam(fused=True).
// Parameters must be CUDA float tensors with requires_grad=true. The returned
// handle uses the dedicated step/zero_grad/free entry points below, not the
// generic bridge_optimizer_* ones.
bridge_optimizer_t bridge_fused_adam_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay
);

void bridge_fused_adam_step(bridge_optimizer_t opt);
void bridge_fused_adam_zero_grad(bridge_optimizer_t opt);
void bridge_free_fused_adam(bridge_optimizer_t opt);

// Losses. All return a scalar (0-dim) tensor handle suitable for .backward().
bridge_tensor_t bridge_mse_loss(bridge_tensor_t input, bridge_tensor_t target);
bridge_tensor_t bridge_l1_loss(bridge_tensor_t input, bridge_tensor_t target);
// targets are int64 class indices of shape [N], input is logits [N, C].
bridge_tensor_t bridge_cross_entropy_loss(
    bridge_tensor_t input_logits,
    bridge_tensor_t targets_int64
);
// targets are int64 class indices of shape [N], input is log_probs [N, C].
bridge_tensor_t bridge_nll_loss(
    bridge_tensor_t input_log_probs,
    bridge_tensor_t targets_int64
);

// Returns the scalar value of a 0-dim tensor.
float bridge_item(bridge_tensor_t bt);

// Tensor initializers for building layer parameters.
// All return owned at::Tensor handles.

bridge_tensor_t bridge_zeros(const uint32_t* sizes, uint32_t dim, bool_t requires_grad);
bridge_tensor_t bridge_ones(const uint32_t* sizes, uint32_t dim, bool_t requires_grad);
bridge_tensor_t bridge_randn(const uint32_t* sizes, uint32_t dim, bool_t requires_grad);
bridge_tensor_t bridge_uniform(const uint32_t* sizes, uint32_t dim, double lo, double hi, bool_t requires_grad);
bridge_tensor_t bridge_kaiming_uniform(
    const uint32_t* sizes, uint32_t dim, int64_t fan_in, bool_t requires_grad);

// Copy data into a libtorch-owned tensor (vs bridge_from_blob which views).
bridge_tensor_t bridge_from_blob_copy(
    const float32_t* data, const uint32_t* sizes, uint32_t dim, bool_t requires_grad);

// In-place addition: a.add_(b * alpha). Used for residual connections that
// preserve a's autograd identity.
void bridge_add_inplace(bridge_tensor_t a, bridge_tensor_t b, double alpha);

void run_tiny_stories(void);

// Ops for CNN / RNN / LM models.
bridge_tensor_t bridge_sigmoid(bridge_tensor_t input);
bridge_tensor_t bridge_tanh(bridge_tensor_t input);
bridge_tensor_t bridge_avg_pool2d(
    bridge_tensor_t input, int kernel_size, int stride, int padding,
    bool ceil_mode, bool count_include_pad);
bridge_tensor_t bridge_adaptive_avg_pool2d(bridge_tensor_t input, int out_h, int out_w);
bridge_tensor_t bridge_cat(const bridge_tensor_t* tensors, uint32_t n, int64_t dim);
bridge_tensor_t bridge_stack(const bridge_tensor_t* tensors, uint32_t n, int64_t dim);
// dtype ids: 0=float32, 1=float16, 2=bfloat16, 3=float8_e4m3fn
bridge_tensor_t bridge_tensor_cast(bridge_tensor_t bt, int32_t dtype_id);

// Batch normalization. weight/bias/running_mean/running_var may have impl=NULL.
// running stats are updated in place when training is true.
bridge_tensor_t bridge_batch_norm(
    bridge_tensor_t input,
    bridge_tensor_t weight,
    bridge_tensor_t bias,
    bridge_tensor_t running_mean,
    bridge_tensor_t running_var,
    bool training,
    double momentum,
    double eps);

// Conv-net operator fusion for training (forward and backward) and
// channels_last helpers. Fused kernels run on CUDA fp32 4-D inputs; anything
// else uses the unfused ATen chain.
bridge_tensor_t bridge_fused_bn_relu(
    bridge_tensor_t input,
    bridge_tensor_t residual,      // NULL: relu(bn(x)), else relu(bn(x) + residual)
    bridge_tensor_t weight,
    bridge_tensor_t bias,
    bridge_tensor_t running_mean,
    bridge_tensor_t running_var,
    bool training,
    double momentum,
    double eps);
bridge_tensor_t bridge_fused_bias_relu(bridge_tensor_t input, bridge_tensor_t bias);
void   bridge_set_fused_ops_enabled(bool_t enabled);
void   bridge_set_bn_cudnn(bool_t enabled);
void   bridge_cuda_profiler_start(void);
// Max-pool (1-byte argmax offsets, gather backward), conv-bias +
// ReLU + max-pool, linear + ReLU (bias-free GEMM + fused epilogue), and a
// fused Inception block (6 handles each: b1, b2a, b2b, b3a, b3b, b4).
bridge_tensor_t bridge_max_pool2d_fused(bridge_tensor_t input, int k, int s, int p);
bridge_tensor_t bridge_bias_relu_max_pool2d(bridge_tensor_t input, bridge_tensor_t bias, int k, int s, int p);
bridge_tensor_t bridge_linear_relu(bridge_tensor_t input, bridge_tensor_t weight, bridge_tensor_t bias);
// Self-attention q/k/v projections of one input (fused backward: one input
// gradient accumulated in the GEMMs, one kernel for the three bias gradients).
void bridge_qkv_proj(bridge_tensor_t input, bridge_tensor_t wq, bridge_tensor_t wk, bridge_tensor_t wv,
                     bridge_tensor_t bq, bridge_tensor_t bk, bridge_tensor_t bv,
                     bridge_tensor_t* q_out, bridge_tensor_t* k_out, bridge_tensor_t* v_out);
// cat([a, b], 1) handing a's gradient to the fused BN that also reads a (DenseNet).
bridge_tensor_t bridge_cat_side(bridge_tensor_t a, bridge_tensor_t b);
// 2x2 / stride-2 average pool (fused NHWC kernels when applicable).
bridge_tensor_t bridge_avg_pool2x2(bridge_tensor_t input);
// s = input + (delta [+ bias]); returns LayerNorm(s) over the last dim (weight /
// ln_bias / bias may be empty handles); s is stored in *s_out when non-null.
bridge_tensor_t bridge_add_layer_norm(bridge_tensor_t input, bridge_tensor_t delta, bridge_tensor_t bias,
                                      bridge_tensor_t weight, bridge_tensor_t ln_bias, double eps,
                                      bridge_tensor_t* s_out);
bridge_tensor_t bridge_inception_fused(bridge_tensor_t input, const bridge_tensor_t* w,
    const bridge_tensor_t* g, const bridge_tensor_t* b, const bridge_tensor_t* rm,
    const bridge_tensor_t* rv, bool training, double momentum, double eps);
// First conv of a residual block; its input gradient is summed inside
// the backward of the fused BN+ReLU that produced the input (no add kernel).
bridge_tensor_t bridge_conv2d_side(bridge_tensor_t input, bridge_tensor_t kernel, int stride, int padding);
// y = relu(bn(x) + bn_r(xr)): ResNet downsample-block tail, both BNs in one op.
bridge_tensor_t bridge_fused_bn2_add_relu(bridge_tensor_t input, bridge_tensor_t weight, bridge_tensor_t bias,
    bridge_tensor_t running_mean, bridge_tensor_t running_var, bridge_tensor_t input_r,
    bridge_tensor_t weight_r, bridge_tensor_t bias_r, bridge_tensor_t running_mean_r,
    bridge_tensor_t running_var_r, bool training, double momentum, double eps);
void   bridge_cuda_profiler_stop(void);
bool_t bridge_fused_ops_available(void);
bridge_tensor_t bridge_to_channels_last(bridge_tensor_t t);
void bridge_param_set_double(bridge_tensor_t t, bool_t to_double);  // tests: fp64 reference
void bridge_manual_seed(int64_t seed);
void bridge_set_tf32(bool_t enabled);
bridge_tensor_t bridge_grads_flat(const bridge_tensor_t* ts, int n);
double bridge_rel_diff(bridge_tensor_t a, bridge_tensor_t b);
void bridge_rel_diff_parts(bridge_tensor_t a, bridge_tensor_t b, const bridge_tensor_t* ts, int n,
                           double* rel, double* norm_b, int64_t* sizes);
void   bridge_param_to_channels_last(bridge_tensor_t t);

// RNN. Multi-output struct (output, hn, cn). For GRU, cn.impl is NULL.
// params is the flat cuDNN-order TensorList (see bridge.cpp).
typedef struct bridge_rnn_out_t {
    bridge_tensor_t output;
    bridge_tensor_t hn;
    bridge_tensor_t cn;
} bridge_rnn_out_t;

bridge_rnn_out_t bridge_lstm(
    bridge_tensor_t input,
    bridge_tensor_t h0,
    bridge_tensor_t c0,
    const bridge_tensor_t* params,
    uint32_t n_params,
    bool has_biases,
    int64_t num_layers,
    double dropout,
    bool train,
    bool bidirectional,
    bool batch_first);

// In-place value copy (no autograd) for loading shared weights / checkpoints
// into existing param tensors.
void bridge_copy_into(bridge_tensor_t dst, bridge_tensor_t src);

// Detached deep copy with its own storage (snapshot of a tensor's values).
bridge_tensor_t bridge_clone(bridge_tensor_t bt);

// Checkpoint/resume serialization.
void bridge_save_tensors(const bridge_tensor_t* ts, uint32_t n, const uint8_t* path);
void bridge_load_tensors_into(const bridge_tensor_t* ts, uint32_t n, const uint8_t* path);
void bridge_save_optimizer(bridge_optimizer_t opt, const uint8_t* path);
void bridge_load_optimizer(bridge_optimizer_t opt, const uint8_t* path);

// Precision axis.
// Autocast (mixed precision). device_type 0=CPU,1=CUDA; dtype_id 1=fp16,2=bf16.
void bridge_autocast_begin(int32_t device_type, int32_t dtype_id);
void bridge_autocast_end(int32_t device_type);
// Peak CUDA caching-allocator bytes on the current device (0 if no CUDA).
int64_t bridge_cuda_max_mem_allocated(void);
void    bridge_cuda_reset_peak_mem(void);
// FP8 scaled matmul (Hopper sm_90+). a:[M,K] row-major, b:[K,N] col-major,
// tensorwise fp32 scales, out_dtype_id (e.g. 2=bf16). Returns impl=NULL off-Hopper.
bridge_tensor_t bridge_scaled_mm(
    bridge_tensor_t a, bridge_tensor_t b,
    bridge_tensor_t scale_a, bridge_tensor_t scale_b,
    int32_t out_dtype_id);

bridge_rnn_out_t bridge_gru(
    bridge_tensor_t input,
    bridge_tensor_t h0,
    const bridge_tensor_t* params,
    uint32_t n_params,
    bool has_biases,
    int64_t num_layers,
    double dropout,
    bool train,
    bool bidirectional,
    bool batch_first);

// Distributed data-parallel training (bridge/lib/dist.cpp, CUDA builds only).
// Uses PyTorch's C++ DDP engine: a c10d NCCL ProcessGroup and c10d::Reducer
// (gradient bucketing, all-reduce overlapped with backward through autograd
// hooks). One rank per GPU. Ranks may be threads of one process (in-process
// HashStore) or separate processes (TCPStore). bridge_ddp_* follow
// torch.nn.parallel.DistributedDataParallel and its defaults (25 MB buckets,
// 1 MB first bucket, buffers broadcast from rank 0 before every forward,
// find_unused_parameters=False).
typedef struct bridge_dist_store_t { void* impl; } bridge_dist_store_t;
typedef struct bridge_dist_pg_t    { void* impl; } bridge_dist_pg_t;
typedef struct bridge_ddp_t        { void* impl; } bridge_ddp_t;

bridge_dist_store_t bridge_dist_store_hash(void);
bridge_dist_store_t bridge_dist_store_tcp(const char* host, int32_t port, int32_t world_size,
                                          bool_t is_server, int32_t timeout_s);
void bridge_dist_store_free(bridge_dist_store_t s);

// Library versions this process uses, for benchmark provenance: writes
// "nccl=<x.y.z>;cudnn=<n>;cudart=<n>" into out (NUL-terminated, truncated to capacity).
void bridge_dist_library_versions(char* out, int32_t capacity);
// Settings read from libtorch when called, for benchmark provenance:
// "tf32_matmul=<0|1>;tf32_cudnn=<0|1>;libtorch_threads=<n>"
void bridge_dist_runtime_settings(char* out, int32_t capacity);

// Binds the calling thread to CUDA device `device_index` (cudaSetDevice + the
// bridge's thread-local default) and builds the NCCL process group.
bridge_dist_pg_t bridge_dist_pg_nccl(bridge_dist_store_t s, int32_t rank, int32_t world_size,
                                     int32_t device_index);
void    bridge_dist_pg_free(bridge_dist_pg_t pg);
void    bridge_dist_bind_process_device(int32_t device);  // one rank per process
int32_t bridge_dist_rank(bridge_dist_pg_t pg);
int32_t bridge_dist_world_size(bridge_dist_pg_t pg);
void    bridge_dist_barrier(bridge_dist_pg_t pg);
// op: 0 = sum, 1 = max, 2 = min. Blocking; result on every rank.
double  bridge_dist_allreduce_scalar(bridge_dist_pg_t pg, double value, int32_t op);
void    bridge_dist_broadcast(bridge_dist_pg_t pg, const bridge_tensor_t* ts, int64_t n, int32_t src);
// max over ranks and tensors of |t - t_on_rank0| (replica divergence check).
double  bridge_dist_max_divergence(bridge_dist_pg_t pg, const bridge_tensor_t* ts, int64_t n);
void    bridge_tensors_copy_(const bridge_tensor_t* dst, const bridge_tensor_t* src, int64_t n);

bridge_ddp_t bridge_ddp_create(bridge_dist_pg_t pg,
                               const bridge_tensor_t* params, int64_t n_params,
                               const bridge_tensor_t* buffers, int64_t n_buffers,
                               double bucket_cap_mb, bool_t broadcast_buffers,
                               bool_t gradient_as_bucket_view,
                               bool_t capture_ready);   // build on a side stream (CUDA-graph capture)
void bridge_ddp_pre_forward(bridge_ddp_t d);    // DDP._pre_forward
void bridge_ddp_post_forward(bridge_ddp_t d);   // DDP._post_forward
void bridge_ddp_free(bridge_ddp_t d);
int64_t bridge_ddp_num_buckets(bridge_ddp_t d);
void bridge_dist_store_set(bridge_dist_store_t s, const char* key, const uint8_t* value, int64_t n);
void bridge_dist_store_get(bridge_dist_store_t s, const char* key, uint8_t* out, int64_t n);  // blocks

// Chapel-native data parallelism (bridge/lib/dist_native.cpp, CUDA builds
// only). No c10d: bucketing and scheduling live in Chapel (lib/BridgeDist.chpl,
// NativeDDP). The bridge exposes NCCL (the copy inside libtorch) plus
// per-bucket flatten / all-reduce / unflatten on a dedicated communication
// stream.
typedef struct bridge_nccl_comm_t { void* impl; } bridge_nccl_comm_t;
typedef struct bridge_native_ddp_t { void* impl; } bridge_native_ddp_t;

int32_t bridge_nccl_unique_id(uint8_t* out);           // writes the id, returns its size (128)
// binds the calling thread to `device` (as bridge_dist_pg_nccl) and joins the communicator
bridge_nccl_comm_t bridge_nccl_comm_init(const uint8_t* id, int32_t world_size, int32_t rank, int32_t device);
void    bridge_nccl_comm_free(bridge_nccl_comm_t c);
// op: 0 = sum, 1 = max, 2 = min. Blocking; result on every rank.
double  bridge_nccl_allreduce_scalar(bridge_nccl_comm_t c, double value, int32_t op);
void    bridge_nccl_broadcast(bridge_nccl_comm_t c, const bridge_tensor_t* ts, int64_t n, int32_t root);
int64_t bridge_tensor_numel(bridge_tensor_t t);

// bucket_of[i] = bucket of params[i]; within a bucket, params keep their order.
// overlap: post-hooks on the parameters' gradient accumulators record a ready
// event per bucket during backward; each bucket's all-reduce waits only for it.
// capture_ready: build and pin the gradient accumulators on a side stream, so
// the step can be captured as a CUDA graph (as c10d's capture_ready).
// grad_view (needs overlap): gradients become slices of the bucket buffers
// (gradient_as_bucket_view); high_priority: high-priority comm stream.
bridge_native_ddp_t bridge_native_ddp_create(bridge_nccl_comm_t c, const bridge_tensor_t* params,
                                             int64_t n_params, const int64_t* bucket_of, int64_t n_buckets,
                                             bool_t overlap, bool_t capture_ready, bool_t grad_view,
                                             bool_t high_priority);
void bridge_native_ddp_arm(bridge_native_ddp_t d);                    // after forward, before backward (overlap)
void bridge_native_ddp_grads_ready(bridge_native_ddp_t d);            // no overlap: wait for the whole backward
void bridge_native_ddp_reduce_bucket(bridge_native_ddp_t d, int64_t b); // flatten, all-reduce (average), unflatten
void bridge_native_ddp_finish(bridge_native_ddp_t d);                 // compute stream waits for the comm stream
void bridge_native_ddp_free(bridge_native_ddp_t d);
// Issuer on another thread: polls bucket readiness
int32_t bridge_native_ddp_bucket_ready(bridge_native_ddp_t d, int64_t b);   // 1 once bucket b's event is recorded
void bridge_native_ddp_bucket_times(bridge_native_ddp_t d, int64_t b, double* ready_time, double* issue_time,
                                    int32_t* ready_cpu);   // ready_cpu: core of the publishing hook
void bridge_native_ddp_set_race_test(bridge_native_ddp_t d, bool_t legacy_signal, int64_t delay_max_us);
typedef struct bridge_backward_thread_t { void* impl; } bridge_backward_thread_t;
bridge_backward_thread_t bridge_backward_start(bridge_tensor_t loss, int32_t device);  // loss.backward() on a new thread
int32_t bridge_backward_done(bridge_backward_thread_t t);   // non-blocking
double  bridge_backward_join(bridge_backward_thread_t t, int32_t* start_cpu, int32_t* end_cpu);  // blocks, returns the end time, frees t
double  bridge_now_seconds(void);                           // steady clock, seconds
void    bridge_os_yield(void);                              // yields the OS thread, not the Chapel task
int32_t bridge_current_cpu(void);                           // sched_getcpu()

#undef proto_bridge_simple

#ifdef __cplusplus
}
#endif

#endif // BRIDGE_H