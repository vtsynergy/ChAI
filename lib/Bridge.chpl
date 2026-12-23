module Bridge {
    // require "bridge.h";
    // require "-ltorch";
    require "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_global_deps";
    require "bridge.h", "-lbridge_objs";

    import Utilities as util;
    use Utilities.Standard;
    use Allocators;

    use CTypes;

    // Persistent at::Tensor handle: an opaque void* to a heap-allocated
    // at::Tensor on the C++ side. Every non-nil impl requires exactly one
    // freeBridgeTensorHandle call.
    extern record bridge_tensor_t {
        var impl: c_ptr(void);
        var was_freed: bool;
    }

    extern "free_bridge_tensor" proc freeBridgeTensorHandle(
        in tensor: bridge_tensor_t): void;

    // Device API. Device IDs: 0=CPU, 1=CUDA:0, 2=CUDA:1, ... A negative
    // device_id in sync means "default device". Multi-GPU is supported
    // per-tensor via bridgeTensorToDevice; the default device picked by useGPU
    // only governs where freshly created tensors land.
    extern "bridge_num_cuda_devices" proc bridgeNumCudaDevicesC(): int(32);
    extern "bridge_set_default_device" proc bridgeSetDefaultDeviceC(in device_id: int(32)): void;
    extern "bridge_get_default_device" proc bridgeGetDefaultDeviceC(): int(32);
    extern "bridge_cuda_sync" proc bridgeCudaSyncC(in device_id: int(32)): void;
    extern "bridge_tensor_device" proc bridgeTensorDeviceC(in bt: bridge_tensor_t): int(32);
    extern "bridge_tensor_to_device" proc bridgeTensorToDeviceC(in bt: bridge_tensor_t, in device_id: int(32)): bridge_tensor_t;

    // Per-task device pinning. useThreadGPU sets the current thread's default
    // device; useGPU sets the process-wide default. Use it inside a coforall
    // over GPUs for single-process multi-GPU data-parallel work.
    extern "bridge_set_thread_device" proc bridgeSetThreadDeviceC(in device_id: int(32)): void;
    extern "bridge_clear_thread_device" proc bridgeClearThreadDeviceC(): void;
    extern "bridge_get_thread_device" proc bridgeGetThreadDeviceC(): int(32);
    extern "bridge_get_current_device" proc bridgeGetCurrentDeviceC(): int(32);

    proc numCudaDevices(): int do
        return bridgeNumCudaDevicesC(): int;

    // Select CUDA:deviceIdx as the default device for freshly created tensors.
    // Throws via util.err if there is no CUDA device or the index is out of
    // range. Never silently degrade to CPU, because that would invalidate any
    // GPU benchmark numbers measured after the call.
    proc useGPU(deviceIdx: int = 0) {
        const n = numCudaDevices();
        if n == 0 then
            util.err("Bridge.useGPU: no CUDA devices visible (libtorch built without CUDA, or no GPU).");
        if deviceIdx < 0 || deviceIdx >= n then
            util.err("Bridge.useGPU: deviceIdx=", deviceIdx, " is out of range [0, ", n, ")");
        bridgeSetDefaultDeviceC((deviceIdx + 1): int(32));
    }

    proc useCPU() do
        bridgeSetDefaultDeviceC(0: int(32));

    // Get the current default device. Returns 0 (CPU) or >0 (CUDA:device_id-1).
    proc defaultDeviceId(): int do
        return bridgeGetDefaultDeviceC(): int;

    proc onGPU(): bool do
        return defaultDeviceId() > 0;

    // Synchronize the CUDA stream for the given device (default: current
    // default device). On CPU this is a no-op. Use this around timed regions
    // when measuring GPU work; without it, async CUDA kernels make wall-clock
    // timings meaningless.
    proc cudaSync(deviceIdx: int = -1) {
        const arg: int(32) =
            if deviceIdx < 0 then -1: int(32)
            else (deviceIdx + 1): int(32);
        bridgeCudaSyncC(arg);
    }

    proc tensorDeviceId(handle: bridge_tensor_t): int do
        return bridgeTensorDeviceC(handle): int;

    // Move (or refcount-share) a tensor to a specific device. Returns a fresh
    // bridge_tensor_t handle; the caller owns it. The original handle is
    // unchanged. Useful for explicit multi-GPU placement.
    proc tensorToDevice(handle: bridge_tensor_t, deviceId: int): bridge_tensor_t do
        return bridgeTensorToDeviceC(handle, deviceId: int(32));

    // Inside a coforall task, useThreadGPU(idx) routes new allocations to
    // CUDA:idx for that task only; other tasks still see the process-wide
    // default. Each task should call clearThreadDevice() on exit; otherwise the
    // thread-local setting stays until the next set.
    proc useThreadGPU(deviceIdx: int) {
        const n = numCudaDevices();
        if n == 0 then
            util.err("Bridge.useThreadGPU: no CUDA devices visible");
        if deviceIdx < 0 || deviceIdx >= n then
            util.err("Bridge.useThreadGPU: deviceIdx=", deviceIdx,
                     " out of range [0, ", n, ")");
        bridgeSetThreadDeviceC((deviceIdx + 1): int(32));
    }

    proc useThreadCPU() do
        bridgeSetThreadDeviceC(0: int(32));

    proc clearThreadDevice() do
        bridgeClearThreadDeviceC();

    // Returns the task-local device id if set, -1 otherwise.
    proc threadDeviceId(): int do
        return bridgeGetThreadDeviceC(): int;

    // Returns the device new tensors will land on: thread-local if set,
    // otherwise the process-wide default.
    proc currentDeviceId(): int do
        return bridgeGetCurrentDeviceC(): int;

    // Push a pool CUDA stream for the current task, so its kernels run
    // concurrently with other tasks' kernels instead of serializing on the
    // default stream. Returns an opaque guard to pass to popStream at the end of
    // the task (same thread, no yield in between). Returns nil on CPU or without
    // CUDA.
    proc pushStream(): c_ptr(void) do
        return bridgeStreamPushFromPoolC();

    // Restore the previous stream and free the guard from pushStream or
    // pushStreamIndexed.
    proc popStream(g: c_ptr(void)) do
        bridgeStreamPopC(g);

    // Bounded stream pool: task `idx` uses one of `numStreams` shared streams
    // (idx % numStreams). Fewer streams means fewer caching-allocator pools and
    // less reserved memory, but less GPU concurrency. For N concurrent tasks,
    // numStreams = N gives the most concurrency and 1 the least memory (kernels
    // serialize). N/2 is a reasonable default for concurrent multi-model work.
    proc pushStreamIndexed(idx: int, numStreams: int): c_ptr(void) do
        return bridgeStreamPushIndexedC(idx: int(32), numStreams: int(32));

    // Enable or disable autograd graph construction for the current task
    // (thread-local). Disable for no-grad inference, then re-enable afterwards.
    proc setGradEnabled(enabled: bool) do
        bridgeSetGradEnabledC(enabled);

    proc gradEnabled(): bool do
        return bridgeIsGradEnabledC();

    // Peak CUDA caching-allocator MB (allocated live / reserved pools).
    proc cudaMemStatsMB(ref allocMB: int, ref reservedMB: int) {
        var a: int(64), r: int(64);
        bridgeCudaMemStatsC(a, r);
        allocMB = (a / (1024*1024)): int;
        reservedMB = (r / (1024*1024)): int;
    }

    // CUDA Graphs: capture a sequence of CUDA kernels and replay it in one
    // submission, amortizing per-op launch overhead. torch.compile(mode=
    // 'reduce-overhead') uses the same primitive, plus Inductor fusion, which
    // would need a Chapel-level tracer to replicate.
    extern record bridge_cuda_graph_t {
        var impl: c_ptr(void);
    }

    extern "bridge_cuda_graph_create" proc bridgeCudaGraphCreateC(): bridge_cuda_graph_t;
    extern "bridge_cuda_graph_destroy" proc bridgeCudaGraphDestroyC(in g: bridge_cuda_graph_t): void;
    extern "bridge_cuda_graph_capture_begin" proc bridgeCudaGraphCaptureBeginC(in g: bridge_cuda_graph_t): void;
    extern "bridge_cuda_graph_capture_begin_mode" proc bridgeCudaGraphCaptureBeginModeC(in g: bridge_cuda_graph_t, in mode: int(32)): void;
    extern "bridge_cuda_graph_capture_end" proc bridgeCudaGraphCaptureEndC(in g: bridge_cuda_graph_t): void;
    extern "bridge_cuda_graph_replay" proc bridgeCudaGraphReplayC(in g: bridge_cuda_graph_t): void;

    // Per-task CUDA stream push/pop (single-locale parallelism).
    extern "bridge_stream_push_from_pool" proc bridgeStreamPushFromPoolC(): c_ptr(void);
    extern "bridge_stream_pop" proc bridgeStreamPopC(in g: c_ptr(void)): void;
    // Bounded stream pool (task idx shares one of numStreams streams).
    extern "bridge_stream_push_indexed" proc bridgeStreamPushIndexedC(in idx: int(32),
                                                                      in num_streams: int(32)): c_ptr(void);

    // Thread-local autograd grad-mode toggle (no_grad inference).
    extern "bridge_set_grad_enabled" proc bridgeSetGradEnabledC(in enabled: bool): void;
    extern "bridge_is_grad_enabled" proc bridgeIsGradEnabledC(): bool;

    // CUDA caching-allocator peak bytes (allocated / reserved).
    extern "bridge_cuda_memory_stats" proc bridgeCudaMemStatsC(ref alloc_peak: int(64),
                                                               ref reserved_peak: int(64)): void;

    // RAII wrapper. Usage:
    //   var g = new owned CudaGraph();
    //   // warmup workload runs ...
    //   g.captureBegin();
    //   <one iteration of the workload>
    //   g.captureEnd();
    //   for i in 0..#N do g.replay();
    class CudaGraph {
        var handle: bridge_cuda_graph_t;

        proc init() {
            this.handle = bridgeCudaGraphCreateC();
        }

        proc deinit() {
            if this.handle.impl != nil then
                bridgeCudaGraphDestroyC(this.handle);
        }

        proc captureBegin() do bridgeCudaGraphCaptureBeginC(this.handle);
        // Thread-local capture mode: for several tasks capturing concurrently in
        // one process (e.g. one DDP rank per GPU, lib/BridgeDist.chpl).
        proc captureBeginThreadLocal() do bridgeCudaGraphCaptureBeginModeC(this.handle, 1);
        proc captureEnd()   do bridgeCudaGraphCaptureEndC(this.handle);
        proc replay()       do bridgeCudaGraphReplayC(this.handle);
    }

    extern record bridge_pt_model_t {
        var pt_module: c_ptr(void);
    }

    extern "free_model" proc freeModelHandle(in model: bridge_pt_model_t): void;

    // Construct a tensor handle from a Chapel-owned float32 buffer. The
    // resulting at::Tensor is a non-owning view over `data`; the Chapel buffer
    // must outlive the handle (or be materialized out via bridgeTensorCopyOut).
    extern "bridge_from_blob" proc bridgeFromBlob(
        in data: c_ptr(real(32)),
        in sizes: c_ptr(uint(32)),
        in dim: uint(32),
        in requires_grad: bool): bridge_tensor_t;

    extern "bridge_tensor_dim" proc bridgeTensorDim(in bt: bridge_tensor_t): uint(32);
    extern "bridge_tensor_sizes" proc bridgeTensorSizes(in bt: bridge_tensor_t, out_sizes: c_ptr(uint(32))): void;
    extern "bridge_tensor_copy_out" proc bridgeTensorCopyOut(in bt: bridge_tensor_t, dst: c_ptr(real(32))): void;
    extern record test_struct_t {
        var field: c_ptr(int(32));
    }

    extern proc hello_world(): void;

    extern record nil_scalar_tensor_t {
        var scalar: real(32);
        var tensor: bridge_tensor_t;
        var is_nil: bool;
        var is_scalar: bool;
        var is_tensor: bool;
    }

    proc tensorHandle(type eltType) type {
        if eltType == real(32) then
            return bridge_tensor_t;
        else {
            compilerWarning("BridgeTensorHandle: Unsupported type");
            return bridge_tensor_t;
        }
    }

    proc torchModuleHandle type do return bridge_pt_model_t;

    extern proc unsafe(const ref arr: [] real(32)): c_ptr(real(32));

    // extern proc load_tensor_from_file(file_path: c_ptrConst(u_char)): bridge_tensor_t; // Working
    extern proc load_tensor_from_file(const file_path: c_ptr(uint(8))): bridge_tensor_t;



    type char_t = uint(8);
    type string_t = c_ptrConst(uint(8));
    extern proc load_tensor_dict_from_file(
        file_path: string_t,
        tensor_key: string_t): bridge_tensor_t;

    extern proc load_run_model(
        model_path: string_t,
        in input: bridge_tensor_t): bridge_tensor_t;

    extern "load_model" proc loadModelC(model_path: string_t): bridge_pt_model_t;
    proc loadModel(modelPath: string): torchModuleHandle {
        const model_path: c_ptr(uint(8)) = c_ptrToConst(modelPath) : c_ptr(uint(8));
        return loadModelC(model_path);
    }

    extern "model_forward" proc modelForward(
        in model: bridge_pt_model_t,
        in input: bridge_tensor_t): bridge_tensor_t;

    extern "accelerator_available" 
        proc acceleratorAvailable(): bool;

    extern "debug_cpu_only_mode" proc debugCpuOnlyMode(mode: bool): void;

    extern proc convolve2d(
        in input: bridge_tensor_t, 
        in kernel: bridge_tensor_t, 
        in bias: bridge_tensor_t, 
        in stride: int(32), 
        in padding: int(32)): bridge_tensor_t;

    extern proc conv2d(
        in input: bridge_tensor_t, 
        in kernel: bridge_tensor_t, 
        in bias: bridge_tensor_t, 
        in stride: int(32), 
        in padding: int(32)): bridge_tensor_t;

    extern proc matmul(in a: bridge_tensor_t, in b: bridge_tensor_t): bridge_tensor_t;

    extern "max_pool2d" proc maxPool2d(
        in input: bridge_tensor_t, 
        in kernel_size: int(32), 
        in stride: int(32),
        in padding: int(32),
        in dilation: int(32)): bridge_tensor_t;

    extern proc resize(
        in input: bridge_tensor_t, 
        in height: int(32), 
        in width: int(32)): bridge_tensor_t;

    extern "imagenet_normalize" proc imageNetNormalize(
        in input: bridge_tensor_t): bridge_tensor_t;

    extern "add_two_arrays" proc addTwoArrays(
        in a: bridge_tensor_t, 
        in b: bridge_tensor_t): bridge_tensor_t;

    extern "split_loop" proc splitLoop(idx: int(64), n: int(64)): void;

    extern "split_loop_filler" proc splitLoopFiller(n: int(64),ret: c_ptr(int(64))): void;

    extern "show_webcam" proc showWebcam(): void;

    extern "run_tiny_stories" proc runTinyStories(): void;

    // extern "capture_webcam_bridge" proc captureWebcam(
    //     in cam_index: int(32)): bridge_tensor_t;


    proc getSizeArray(const ref arr: [] ?eltType): [] int(32) {
        var sizes: [0..<arr.rank] int(32);
        for i in 0..<arr.rank do
            sizes[i] = arr.dim(i).size : int(32);
        return sizes;
    }

    proc bridgeTensorShape(param dim: int, result: bridge_tensor_t): dim*int {
        var sizes_buf: [0..<dim] uint(32);
        bridgeTensorSizes(result, c_ptrTo(sizes_buf));
        var shape: dim*int;
        for i in 0..<dim do
            shape[i] = sizes_buf[i] : int;
        return shape;
    }

    proc bridgeTensorToArray(param rank: int,package: bridge_tensor_t): [] real(32) {
        if package.was_freed then
            util.err("BridgeTensorToArray: Tensor has already been freed");
        const shape = bridgeTensorShape(rank, package);
        const dom = util.domainFromShape((...shape));
        var result: [dom] real(32);
        bridgeTensorCopyOut(package, c_ptrTo(result));
        freeBridgeTensor(package);
        return result;
    }


    proc bridgeTensorToExistingArray(ref existing: [] real(32),package: bridge_tensor_t) {
        if package.was_freed then
            util.err("BridgeTensorToArray: Tensor has already been freed");
        const shape = bridgeTensorShape(existing.rank, package);
        if existing.shape != shape then
            util.err("BridgeTensorToExistingArray: Shape mismatch");
        bridgeTensorCopyOut(package, c_ptrTo(existing));
        freeBridgeTensor(package);
    }

    proc freeBridgeTensor(handle: bridge_tensor_t) {
        if !handle.was_freed && handle.impl != nil {
            freeBridgeTensorHandle(handle);
        }
    }

    proc createBridgeTensor(const ref data: [] real(32), requiresGrad: bool = false): bridge_tensor_t {
        const sizeArr = getSizeArray(data);
        var sizes_buf: [0..<data.rank] uint(32);
        for i in 0..<data.rank do
            sizes_buf[i] = sizeArr[i] : uint(32);
        return bridgeFromBlob(
            c_ptrToConst(data) : c_ptr(real(32)),
            c_ptrTo(sizes_buf),
            data.rank: uint(32),
            requiresGrad
        );
    }

    extern proc gelu(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc logsigmoid(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc mish(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc relu(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc relu6(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc selu(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc silu(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc softsign(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc tanhshrink(in input: bridge_tensor_t): bridge_tensor_t;

    extern proc rrelu(
        in input: bridge_tensor_t,
        in lower: real(32),
        in upper: real(32),
        in training: bool
    ) : bridge_tensor_t;

    extern proc hardshrink(
        in input: bridge_tensor_t,
        in alpha: real(32)
    ) : bridge_tensor_t;

    extern proc hardtanh(
        in input: bridge_tensor_t,
        in minVal : real(32),
        in maxVal : real(32)
    ) : bridge_tensor_t;

    extern proc elu(
        in input: bridge_tensor_t,
        in alpha: real(32)
    ) : bridge_tensor_t;

    extern proc softplus(
        in input : bridge_tensor_t,
        in beta : real(32),
        in threshold : real(32)
    ) : bridge_tensor_t;

    extern proc threshold(
        in input : bridge_tensor_t,
        in threshold : real(32),
        in value : real(32)
    ) : bridge_tensor_t;

    extern proc celu(
        in input : bridge_tensor_t,
        in alpha : real(32)
    ) : bridge_tensor_t;

    extern "leaky_relu" proc leakyRelu(
        in input : bridge_tensor_t,
        in negativeSlope : real(32)
    ) : bridge_tensor_t;

    extern proc softshrink(
        in input : bridge_tensor_t,
        in alpha : real(32)
    ) : bridge_tensor_t;

    extern proc softmax(
        in input : bridge_tensor_t,
        in dim : int(64)
    ) : bridge_tensor_t;

    extern proc softmin(
        in input : bridge_tensor_t,
        in dim : int(64)
    ) : bridge_tensor_t;

    extern proc dropout(
        in input : bridge_tensor_t,
        in p : real,
        in training : bool
    ) : bridge_tensor_t;

    extern "alpha_dropout" proc alphaDropout(
        in input : bridge_tensor_t,
        in p : real,
        in training : bool
    ) : bridge_tensor_t;

    extern "feature_alpha_dropout" proc featureAlphaDropout(
        in input : bridge_tensor_t,
        in p : real,
        in training : bool
    ) : bridge_tensor_t;

    extern proc dropout2d(
        in input : bridge_tensor_t,
        in p : real,
        in training : bool
    ) : bridge_tensor_t;

    extern proc dropout3d(
        in input : bridge_tensor_t,
        in p : real,
        in training : bool
    ) : bridge_tensor_t;

    // Externs: ops for CNN / RNN / LM models.

    extern "bridge_sigmoid" proc bridgeSigmoid(in input: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_tanh" proc bridgeTanh(in input: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_avg_pool2d" proc bridgeAvgPool2d(
        in input: bridge_tensor_t, in kernel_size: int(32), in stride: int(32),
        in padding: int(32), in ceil_mode: bool, in count_include_pad: bool): bridge_tensor_t;
    extern "bridge_adaptive_avg_pool2d" proc bridgeAdaptiveAvgPool2d(
        in input: bridge_tensor_t, in out_h: int(32), in out_w: int(32)): bridge_tensor_t;
    extern "bridge_cat" proc bridgeCat(
        in tensors: c_ptr(bridge_tensor_t), in n: uint(32), in dim: int(64)): bridge_tensor_t;
    extern "bridge_stack" proc bridgeStack(
        in tensors: c_ptr(bridge_tensor_t), in n: uint(32), in dim: int(64)): bridge_tensor_t;
    extern "bridge_tensor_cast" proc bridgeTensorCast(
        in bt: bridge_tensor_t, in dtype_id: int(32)): bridge_tensor_t;

    // Batch normalization.
    extern "bridge_batch_norm" proc bridgeBatchNorm(
        in input: bridge_tensor_t,
        in weight: bridge_tensor_t,
        in bias: bridge_tensor_t,
        in running_mean: bridge_tensor_t,
        in running_var: bridge_tensor_t,
        in training: bool,
        in momentum: real(64),
        in eps: real(64)): bridge_tensor_t;

    // Conv-net operator fusion and channels_last.
    extern "bridge_fused_bn_relu" proc bridgeFusedBnRelu(
        in input: bridge_tensor_t,
        in residual: bridge_tensor_t,
        in weight: bridge_tensor_t,
        in bias: bridge_tensor_t,
        in running_mean: bridge_tensor_t,
        in running_var: bridge_tensor_t,
        in training: bool,
        in momentum: real(64),
        in eps: real(64)): bridge_tensor_t;
    extern "bridge_fused_bias_relu" proc bridgeFusedBiasRelu(
        in input: bridge_tensor_t, in bias: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_set_fused_ops_enabled" proc bridgeSetFusedOpsEnabled(in enabled: bool): void;
    extern "bridge_fused_ops_available" proc bridgeFusedOpsAvailable(): bool;
    extern "bridge_set_bn_cudnn" proc bridgeSetBnCudnn(in enabled: bool): void;
    extern "bridge_cuda_profiler_start" proc bridgeCudaProfilerStart(): void;
    extern "bridge_cuda_profiler_stop" proc bridgeCudaProfilerStop(): void;
    // Max-pool, conv-bias+ReLU+max-pool, linear+ReLU, Inception block.
    extern "bridge_max_pool2d_fused" proc bridgeMaxPool2dFused(
        in input: bridge_tensor_t, in k: int(32), in s: int(32), in p: int(32)): bridge_tensor_t;
    extern "bridge_bias_relu_max_pool2d" proc bridgeBiasReluMaxPool2d(
        in input: bridge_tensor_t, in bias: bridge_tensor_t,
        in k: int(32), in s: int(32), in p: int(32)): bridge_tensor_t;
    extern "bridge_linear_relu" proc bridgeLinearRelu(
        in input: bridge_tensor_t, in weight: bridge_tensor_t, in bias: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_qkv_proj" proc bridgeQkvProj(
        in input: bridge_tensor_t, in wq: bridge_tensor_t, in wk: bridge_tensor_t, in wv: bridge_tensor_t,
        in bq: bridge_tensor_t, in bk: bridge_tensor_t, in bv: bridge_tensor_t,
        qOut: c_ptr(bridge_tensor_t), kOut: c_ptr(bridge_tensor_t), vOut: c_ptr(bridge_tensor_t));
    extern "bridge_cat_side" proc bridgeCatSide(in a: bridge_tensor_t, in b: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_avg_pool2x2" proc bridgeAvgPool2x2(in input: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_add_layer_norm" proc bridgeAddLayerNorm(
        in input: bridge_tensor_t, in delta: bridge_tensor_t, in bias: bridge_tensor_t,
        in weight: bridge_tensor_t, in lnBias: bridge_tensor_t, eps: real(64),
        sOut: c_ptr(bridge_tensor_t)): bridge_tensor_t;
    extern "bridge_inception_fused" proc bridgeInceptionFused(
        in input: bridge_tensor_t, w: c_ptr(bridge_tensor_t), g: c_ptr(bridge_tensor_t),
        b: c_ptr(bridge_tensor_t), rm: c_ptr(bridge_tensor_t), rv: c_ptr(bridge_tensor_t),
        in training: bool, in momentum: real(64), in eps: real(64)): bridge_tensor_t;
    // Residual-block first conv (input grad summed in the producer's backward).
    extern "bridge_conv2d_side" proc bridgeConv2dSide(
        in input: bridge_tensor_t, in kernel: bridge_tensor_t,
        in stride: int(32), in padding: int(32)): bridge_tensor_t;
    extern "bridge_fused_bn2_add_relu" proc bridgeFusedBn2AddRelu(
        in input: bridge_tensor_t, in weight: bridge_tensor_t, in bias: bridge_tensor_t,
        in runningMean: bridge_tensor_t, in runningVar: bridge_tensor_t,
        in inputR: bridge_tensor_t, in weightR: bridge_tensor_t, in biasR: bridge_tensor_t,
        in runningMeanR: bridge_tensor_t, in runningVarR: bridge_tensor_t,
        in training: bool, in momentum: real(64), in eps: real(64)): bridge_tensor_t;
    extern "bridge_to_channels_last" proc bridgeToChannelsLast(in t: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_param_to_channels_last" proc bridgeParamToChannelsLast(in t: bridge_tensor_t): void;
    extern "bridge_param_set_double" proc bridgeParamSetDouble(in t: bridge_tensor_t, in toDouble: bool): void;
    extern "bridge_manual_seed" proc bridgeManualSeed(in seed: int(64)): void;
    extern "bridge_set_tf32" proc bridgeSetTf32(in enabled: bool): void;
    extern "bridge_grads_flat" proc bridgeGradsFlat(ts: c_ptr(bridge_tensor_t), in n: c_int): bridge_tensor_t;
    extern "bridge_rel_diff" proc bridgeRelDiff(in a: bridge_tensor_t, in b: bridge_tensor_t): real(64);
    extern "bridge_rel_diff_parts" proc bridgeRelDiffParts(in a: bridge_tensor_t, in b: bridge_tensor_t,
        ts: c_ptr(bridge_tensor_t), in n: c_int, rel: c_ptr(real(64)), normB: c_ptr(real(64)),
        sizes: c_ptr(int(64))): void;

    // RNN (LSTM / GRU).
    extern record bridge_rnn_out_t {
        var output: bridge_tensor_t;
        var hn: bridge_tensor_t;
        var cn: bridge_tensor_t;
    }

    extern "bridge_lstm" proc bridgeLstm(
        in input: bridge_tensor_t,
        in h0: bridge_tensor_t,
        in c0: bridge_tensor_t,
        in params: c_ptr(bridge_tensor_t),
        in n_params: uint(32),
        in has_biases: bool,
        in num_layers: int(64),
        in dropout: real(64),
        in train: bool,
        in bidirectional: bool,
        in batch_first: bool): bridge_rnn_out_t;

    extern "bridge_copy_into" proc bridgeCopyInto(in dst: bridge_tensor_t, in src: bridge_tensor_t): void;
    extern "bridge_clone" proc bridgeClone(in bt: bridge_tensor_t): bridge_tensor_t;

    // Checkpoint/resume serialization.
    extern "bridge_save_tensors" proc bridgeSaveTensors(in ts: c_ptr(bridge_tensor_t), in n: uint(32), in path: c_ptr(uint(8))): void;
    extern "bridge_load_tensors_into" proc bridgeLoadTensorsInto(in ts: c_ptr(bridge_tensor_t), in n: uint(32), in path: c_ptr(uint(8))): void;
    extern "bridge_save_optimizer" proc bridgeSaveOptimizer(in opt: bridge_optimizer_t, in path: c_ptr(uint(8))): void;
    extern "bridge_load_optimizer" proc bridgeLoadOptimizer(in opt: bridge_optimizer_t, in path: c_ptr(uint(8))): void;

    // Mixed precision (autocast, FP8 scaled matmul) and peak CUDA memory.
    extern "bridge_autocast_begin" proc bridgeAutocastBegin(in device_type: int(32), in dtype_id: int(32)): void;
    extern "bridge_autocast_end" proc bridgeAutocastEnd(in device_type: int(32)): void;
    extern "bridge_cuda_max_mem_allocated" proc bridgeCudaMaxMemAllocated(): int(64);
    extern "bridge_cuda_reset_peak_mem" proc bridgeCudaResetPeakMem(): void;
    extern "bridge_scaled_mm" proc bridgeScaledMm(
        in a: bridge_tensor_t, in b: bridge_tensor_t,
        in scale_a: bridge_tensor_t, in scale_b: bridge_tensor_t,
        in out_dtype_id: int(32)): bridge_tensor_t;

    // RAII mixed-precision region: `{ var ac = new Autocast(1, 2); ...forward... }`.
    // deviceType 0=CPU, 1=CUDA; dtypeId 1=fp16, 2=bf16. Keep backward and the
    // optimizer step outside the region.
    record Autocast {
        var dt: int(32);
        proc init(deviceType: int, dtypeId: int) {
            this.dt = deviceType: int(32);
            init this;
            bridgeAutocastBegin(this.dt, dtypeId: int(32));
        }
        proc deinit() { bridgeAutocastEnd(this.dt); }
    }

    extern "bridge_gru" proc bridgeGru(
        in input: bridge_tensor_t,
        in h0: bridge_tensor_t,
        in params: c_ptr(bridge_tensor_t),
        in n_params: uint(32),
        in has_biases: bool,
        in num_layers: int(64),
        in dropout: real(64),
        in train: bool,
        in bidirectional: bool,
        in batch_first: bool): bridge_rnn_out_t;

    // Externs: transformer primitives, shape ops, reductions, elementwise,
    // autograd-friendly construction.

    extern "bridge_from_blob_int64" proc bridgeFromBlobInt64(
        in data: c_ptr(int(64)),
        in sizes: c_ptr(uint(32)),
        in dim: uint(32)): bridge_tensor_t;

    extern "bridge_embedding" proc bridgeEmbedding(
        in weight: bridge_tensor_t,
        in indices: bridge_tensor_t,
        in padding_idx: int(64)): bridge_tensor_t;

    extern "bridge_layer_norm" proc bridgeLayerNorm(
        in input: bridge_tensor_t,
        in normalized_shape: c_ptr(uint(32)),
        in normalized_dim: uint(32),
        in weight: bridge_tensor_t,
        in bias: bridge_tensor_t,
        in eps: real(64)): bridge_tensor_t;

    extern "bridge_transpose" proc bridgeTranspose(in input: bridge_tensor_t, in dim0: int(64), in dim1: int(64)): bridge_tensor_t;
    extern "bridge_permute" proc bridgePermute(in input: bridge_tensor_t, in dims: c_ptr(int(64)), in ndims: uint(32)): bridge_tensor_t;
    extern "bridge_reshape" proc bridgeReshape(in input: bridge_tensor_t, in sizes: c_ptr(int(64)), in ndims: uint(32)): bridge_tensor_t;
    extern "bridge_view" proc bridgeView(in input: bridge_tensor_t, in sizes: c_ptr(int(64)), in ndims: uint(32)): bridge_tensor_t;
    extern "bridge_slice" proc bridgeSlice(in input: bridge_tensor_t, in dim: int(64), in start: int(64), in stop: int(64), in step: int(64)): bridge_tensor_t;
    extern "bridge_unsqueeze" proc bridgeUnsqueeze(in input: bridge_tensor_t, in dim: int(64)): bridge_tensor_t;
    extern "bridge_squeeze" proc bridgeSqueeze(in input: bridge_tensor_t, in dim: int(64)): bridge_tensor_t;
    extern "bridge_contiguous" proc bridgeContiguous(in input: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_sum_dim" proc bridgeSumDim(in input: bridge_tensor_t, in dim: int(64), in keepdim: bool): bridge_tensor_t;
    extern "bridge_mean_dim" proc bridgeMeanDim(in input: bridge_tensor_t, in dim: int(64), in keepdim: bool): bridge_tensor_t;
    extern "bridge_var_dim" proc bridgeVarDim(in input: bridge_tensor_t, in dim: int(64), in unbiased: bool, in keepdim: bool): bridge_tensor_t;
    extern "bridge_sum_all" proc bridgeSumAll(in input: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_mean_all" proc bridgeMeanAll(in input: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_mul" proc bridgeMul(in a: bridge_tensor_t, in b: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_div" proc bridgeDiv(in a: bridge_tensor_t, in b: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_sub" proc bridgeSub(in a: bridge_tensor_t, in b: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_mul_scalar" proc bridgeMulScalar(in a: bridge_tensor_t, in s: real(64)): bridge_tensor_t;
    extern "bridge_add_scalar" proc bridgeAddScalar(in a: bridge_tensor_t, in s: real(64)): bridge_tensor_t;
    extern "bridge_div_scalar" proc bridgeDivScalar(in a: bridge_tensor_t, in s: real(64)): bridge_tensor_t;
    extern "bridge_pow_scalar" proc bridgePowScalar(in a: bridge_tensor_t, in s: real(64)): bridge_tensor_t;

    extern "bridge_exp" proc bridgeExp(in a: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_log" proc bridgeLog(in a: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_sqrt" proc bridgeSqrt(in a: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_neg" proc bridgeNeg(in a: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_linear" proc bridgeLinear(
        in input: bridge_tensor_t,
        in weight: bridge_tensor_t,
        in bias: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_scaled_dot_product_attention" proc bridgeScaledDotProductAttention(
        in query: bridge_tensor_t,
        in key: bridge_tensor_t,
        in value: bridge_tensor_t,
        in attn_mask: bridge_tensor_t,
        in dropout_p: real(64),
        in is_causal: bool): bridge_tensor_t;

    // Externs: autograd, optimizer, loss.

    extern "bridge_set_requires_grad" proc bridgeSetRequiresGrad(in bt: bridge_tensor_t, in requires_grad: bool): void;
    extern "bridge_requires_grad" proc bridgeRequiresGrad(in bt: bridge_tensor_t): bool;
    extern "bridge_backward" proc bridgeBackward(in loss: bridge_tensor_t, in retain_graph: bool): void;
    extern "bridge_get_grad" proc bridgeGetGrad(in bt: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_zero_grad" proc bridgeZeroGrad(in bt: bridge_tensor_t): void;
    extern "bridge_detach" proc bridgeDetach(in bt: bridge_tensor_t): bridge_tensor_t;

    extern record bridge_optimizer_t {
        var impl: c_ptr(void);
    }

    extern "free_optimizer" proc freeOptimizer(in opt: bridge_optimizer_t): void;

    extern "bridge_adam_create" proc bridgeAdamCreate(
        in params: c_ptr(bridge_tensor_t),
        in num_params: uint(32),
        in lr: real(64),
        in beta1: real(64),
        in beta2: real(64),
        in eps: real(64),
        in weight_decay: real(64)): bridge_optimizer_t;

    extern "bridge_sgd_create" proc bridgeSgdCreate(
        in params: c_ptr(bridge_tensor_t),
        in num_params: uint(32),
        in lr: real(64),
        in momentum: real(64),
        in dampening: real(64),
        in weight_decay: real(64),
        in nesterov: bool): bridge_optimizer_t;

    extern "bridge_optimizer_step" proc bridgeOptimizerStep(in opt: bridge_optimizer_t): void;
    extern "bridge_optimizer_zero_grad" proc bridgeOptimizerZeroGrad(in opt: bridge_optimizer_t): void;

    extern "bridge_fused_adam_create" proc bridgeFusedAdamCreate(
        in params: c_ptr(bridge_tensor_t),
        in num_params: uint(32),
        in lr: real(64),
        in beta1: real(64),
        in beta2: real(64),
        in eps: real(64),
        in weight_decay: real(64)): bridge_optimizer_t;

    extern "bridge_fused_adam_step" proc bridgeFusedAdamStep(in opt: bridge_optimizer_t): void;
    extern "bridge_fused_adam_zero_grad" proc bridgeFusedAdamZeroGrad(in opt: bridge_optimizer_t): void;
    extern "bridge_free_fused_adam" proc bridgeFreeFusedAdam(in opt: bridge_optimizer_t): void;

    extern "bridge_mse_loss" proc bridgeMseLoss(in input: bridge_tensor_t, in target: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_l1_loss" proc bridgeL1Loss(in input: bridge_tensor_t, in target: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_cross_entropy_loss" proc bridgeCrossEntropyLoss(in input_logits: bridge_tensor_t, in targets: bridge_tensor_t): bridge_tensor_t;
    extern "bridge_nll_loss" proc bridgeNllLoss(in input_log_probs: bridge_tensor_t, in targets: bridge_tensor_t): bridge_tensor_t;

    extern "bridge_item" proc bridgeItem(in bt: bridge_tensor_t): real(32);

    // Tensor initializers for layer parameter construction.
    extern "bridge_zeros" proc bridgeZeros(in sizes: c_ptr(uint(32)), in dim: uint(32), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_ones" proc bridgeOnes(in sizes: c_ptr(uint(32)), in dim: uint(32), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_randn" proc bridgeRandn(in sizes: c_ptr(uint(32)), in dim: uint(32), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_uniform" proc bridgeUniform(in sizes: c_ptr(uint(32)), in dim: uint(32), in lo: real(64), in hi: real(64), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_kaiming_uniform" proc bridgeKaimingUniform(in sizes: c_ptr(uint(32)), in dim: uint(32), in fan_in: int(64), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_from_blob_copy" proc bridgeFromBlobCopy(in data: c_ptr(real(32)), in sizes: c_ptr(uint(32)), in dim: uint(32), in requires_grad: bool): bridge_tensor_t;
    extern "bridge_add_inplace" proc bridgeAddInplace(in a: bridge_tensor_t, in b: bridge_tensor_t, in alpha: real(64)): void;

    proc createBridgeTensorWithShape(const ref data: [] real(32),shape: ?rank*int, requiresGrad: bool = false): bridge_tensor_t {
        var sizes_buf: [0..<rank] uint(32);
        for i in 0..<rank do
            sizes_buf[i] = shape(i) : uint(32);
        return bridgeFromBlob(
            c_ptrToConst(data) : c_ptr(real(32)),
            c_ptrTo(sizes_buf),
            rank: uint(32),
            requiresGrad
        );
    }

    // BridgeTensor is the lifecycle-anchor wrapper for a bridge_tensor_t. Its
    // deinit fires the C-side delete exactly once. Use this anywhere you need a
    // tensor handle whose lifetime is tied to a Chapel scope rather than managed
    // explicitly via freeBridgeTensor.
    class BridgeTensor {
        var handle: bridge_tensor_t;

        proc init(bt: bridge_tensor_t) do
            this.handle = bt;

        proc init(const ref data: [] real(32), requiresGrad: bool = false) {
            this.handle = createBridgeTensor(data, requiresGrad);
        }

        proc deinit() {
            if !this.handle.was_freed && this.handle.impl != nil {
                freeBridgeTensorHandle(this.handle);
                this.handle.was_freed = true;
            }
        }

        proc getShape(param dim: int): dim*int do
            return bridgeTensorShape(dim, this.handle);

        // autograd surface

        proc setRequiresGrad(rg: bool) do
            bridgeSetRequiresGrad(this.handle, rg);

        proc requiresGrad(): bool do
            return bridgeRequiresGrad(this.handle);

        // Runs backward on this tensor (treated as a scalar loss). Gradients
        // accumulate on requires_grad=true leaves reachable from this tensor.
        proc backward(retainGraph: bool = false) do
            bridgeBackward(this.handle, retainGraph);

        // Returns a fresh owned BridgeTensor wrapping this.grad. If no grad has
        // been computed, the returned tensor's handle.impl will be nil.
        proc grad(): owned BridgeTensor do
            return new BridgeTensor(bridgeGetGrad(this.handle));

        proc zeroGrad() do
            bridgeZeroGrad(this.handle);

        // Returns a new owned BridgeTensor detached from the autograd graph.
        proc detach(): owned BridgeTensor do
            return new BridgeTensor(bridgeDetach(this.handle));

        // For scalar (0-dim) tensors only: get the numeric value.
        proc item(): real(32) do
            return bridgeItem(this.handle);

        // Materialize to a Chapel ndarray of given rank.
        proc toArray(param rank: int): [] real(32) {
            // bridgeTensorToArray frees its handle, but this handle is freed by
            // deinit, so copy out without freeing.
            const shape = bridgeTensorShape(rank, this.handle);
            const dom = util.domainFromShape((...shape));
            var result: [dom] real(32);
            bridgeTensorCopyOut(this.handle, c_ptrTo(result));
            return result;
        }

        // Device introspection / migration on the class wrapper.
        // deviceId(): 0 for CPU, k+1 for CUDA:k.
        proc deviceId(): int do
            return bridgeTensorDeviceC(this.handle): int;

        // Returns a new owned BridgeTensor on the requested device. The
        // original (self) is unchanged. If source and target devices match,
        // the result refcount-shares storage with the original.
        proc to(deviceId: int): owned BridgeTensor do
            return new BridgeTensor(bridgeTensorToDeviceC(this.handle, deviceId: int(32)));
    }

    // Common optimizer interface so benchmarks can hold an
    // `owned BridgeOptimizer` and pick the concrete optimizer at runtime
    // (e.g. per-tensor Adam vs fused Adam) with virtual step()/zeroGrad().
    class BridgeOptimizer {
        proc step() { }
        proc zeroGrad() { }
    }

    // Adam optimizer wrapper. Owns the underlying torch::optim::Adam handle
    // (per-tensor: step() launches a handful of kernels per parameter).
    class Adam : BridgeOptimizer {
        var handle: bridge_optimizer_t;

        // Construct from a list of parameter handles. Parameters must have
        // requires_grad=true. The optimizer holds refcount-shared copies of
        // the underlying at::Tensors, so step() updates them in place and
        // Chapel sees the changes through the same BridgeTensor wrappers.
        proc init(const ref params: [] bridge_tensor_t,
                  lr: real(64) = 1e-3,
                  beta1: real(64) = 0.9,
                  beta2: real(64) = 0.999,
                  eps: real(64) = 1e-8,
                  weightDecay: real(64) = 0.0) {
            this.handle = bridgeAdamCreate(
                c_ptrToConst(params): c_ptr(bridge_tensor_t),
                params.size: uint(32),
                lr, beta1, beta2, eps, weightDecay
            );
        }

        proc deinit() {
            if this.handle.impl != nil {
                freeOptimizer(this.handle);
            }
        }

        override proc step() do bridgeOptimizerStep(this.handle);
        override proc zeroGrad() do bridgeOptimizerZeroGrad(this.handle);
    }

    // Fused (multi-tensor) Adam. step() issues a single at::_fused_adam_ over
    // all parameters at once and matches torch.optim.Adam(fused=True)
    // numerically. Parameters must be CUDA float tensors with requires_grad.
    class FusedAdam : BridgeOptimizer {
        var handle: bridge_optimizer_t;

        proc init(const ref params: [] bridge_tensor_t,
                  lr: real(64) = 1e-3,
                  beta1: real(64) = 0.9,
                  beta2: real(64) = 0.999,
                  eps: real(64) = 1e-8,
                  weightDecay: real(64) = 0.0) {
            this.handle = bridgeFusedAdamCreate(
                c_ptrToConst(params): c_ptr(bridge_tensor_t),
                params.size: uint(32),
                lr, beta1, beta2, eps, weightDecay
            );
        }

        proc deinit() {
            if this.handle.impl != nil {
                bridgeFreeFusedAdam(this.handle);
            }
        }

        override proc step() do bridgeFusedAdamStep(this.handle);
        override proc zeroGrad() do bridgeFusedAdamZeroGrad(this.handle);
    }

    // SGD optimizer wrapper.
    class SGD : BridgeOptimizer {
        var handle: bridge_optimizer_t;

        proc init(const ref params: [] bridge_tensor_t,
                  lr: real(64),
                  momentum: real(64) = 0.0,
                  dampening: real(64) = 0.0,
                  weightDecay: real(64) = 0.0,
                  nesterov: bool = false) {
            this.handle = bridgeSgdCreate(
                c_ptrToConst(params): c_ptr(bridge_tensor_t),
                params.size: uint(32),
                lr, momentum, dampening, weightDecay, nesterov
            );
        }

        proc deinit() {
            if this.handle.impl != nil {
                freeOptimizer(this.handle);
            }
        }

        override proc step() do bridgeOptimizerStep(this.handle);
        override proc zeroGrad() do bridgeOptimizerZeroGrad(this.handle);
    }

    // Loss helpers: return an owned BridgeTensor wrapping the scalar loss.

    proc mseLoss(const ref input: borrowed BridgeTensor,
                 const ref target: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(bridgeMseLoss(input.handle, target.handle));

    proc l1Loss(const ref input: borrowed BridgeTensor,
                const ref target: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(bridgeL1Loss(input.handle, target.handle));

    proc crossEntropyLoss(const ref logits: borrowed BridgeTensor,
                          const ref targets: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(bridgeCrossEntropyLoss(logits.handle, targets.handle));

    proc nllLoss(const ref logProbs: borrowed BridgeTensor,
                 const ref targets: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(bridgeNllLoss(logProbs.handle, targets.handle));
}