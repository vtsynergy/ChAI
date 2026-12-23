#include <bridge.h>

#include <torch/torch.h>
#include <ATen/ATen.h>

#include <torch/script.h>
#include <iostream>
#include <fstream>
#include <string>
#include <cstring>
#include <sstream>
#include <cstdlib>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

// Include the CUDA stream header only when libtorch was built with CUDA.
// __has_include keeps the source portable across CPU-only and CUDA libtorch
// zips so a CPU-only build still works.
#if defined(__has_include)
#  if __has_include(<c10/cuda/CUDAStream.h>)
#    include <c10/cuda/CUDAStream.h>
#    define BRIDGE_HAS_CUDA 1
#  endif
#  if __has_include(<ATen/cuda/CUDAContext.h>)
#    include <ATen/cuda/CUDAContext.h>
#  endif
#  if __has_include(<ATen/cuda/CUDAGraph.h>)
#    include <ATen/cuda/CUDAGraph.h>
#    include <c10/cuda/CUDAGuard.h>
#    include <c10/cuda/CUDACachingAllocator.h>
#    define BRIDGE_HAS_CUDAGRAPH 1
#  endif
#  if __has_include(<ATen/autocast_mode.h>)
#    include <ATen/autocast_mode.h>
#    define BRIDGE_HAS_AUTOCAST 1
#  endif
#  if __has_include(<c10/cuda/CUDACachingAllocator.h>)
#    include <c10/cuda/CUDACachingAllocator.h>
#    define BRIDGE_HAS_CUDA_ALLOCATOR 1
#  endif
#endif



namespace tnf = torch::nn::functional;


#define def_bridge_simple(Name) \
    extern "C" bridge_tensor_t Name(bridge_tensor_t input) { \
        const auto& t_input = bridge_to_torch(input); \
        auto t_output = torch::nn::functional::Name(t_input); \
        return torch_to_bridge(std::move(t_output)); \
    }

// Globals


// Default device starts as CPU. Callers opt in to CUDA via
// bridge_set_default_device. CUDA is not auto-detected at startup, so CPU
// behavior stays reproducible unless GPU is explicitly requested.
torch::Device best_device = torch::Device(torch::kCPU);

// Thread-local override of best_device. A Chapel coforall over GPU IDs uses it
// so each task allocates on its own CUDA device within one process. When
// tls_dev_set is false the thread uses the process-wide best_device.
static thread_local bool          tls_dev_set = false;
static thread_local torch::Device tls_dev{torch::kCPU};

// Forward declaration so bridge_cuda_sync (defined below, before the device
// API block) can call the device accessor.
torch::Device get_current_device();

// FP32 everywhere. Returning FP16 on GPU would silently change numerics vs the
// CPU path, so CPU and GPU runs stay comparable in FP32. FP16/BF16/autocast is
// an opt-in axis.
torch::ScalarType best_dtype = torch::kFloat32;

// Autograd is enabled by default. Tensors created via bridge_from_blob with
// requires_grad=false (the callers' default) do not build a graph, so inference
// behavior is unchanged.

bool debug_cpu_only = false;

// device_id encoding
//   0   = CPU
//   1   = CUDA:0
//   2   = CUDA:1
//   ... = CUDA:(device_id - 1)
//   <0  = "use current default device" (for sync APIs)
// Out-of-range CUDA indices clamp to CUDA:0 with a stderr warning so a stale
// caller never silently misroutes a tensor.
static torch::Device parse_device_id(int32_t device_id) {
    if (device_id <= 0) return torch::Device(torch::kCPU);
#ifdef BRIDGE_HAS_CUDA
    if (!torch::hasCUDA()) {
        std::cerr << "[bridge] parse_device_id: CUDA requested (id=" << device_id
                  << ") but libtorch reports no CUDA available; falling back to CPU.\n";
        std::cerr.flush();
        return torch::Device(torch::kCPU);
    }
    int64_t n_cuda = (int64_t)torch::cuda::device_count();
    int64_t cuda_idx = (int64_t)device_id - 1;
    if (cuda_idx >= n_cuda) {
        std::cerr << "[bridge] parse_device_id: requested CUDA:" << cuda_idx
                  << " but only " << n_cuda << " CUDA device(s) visible; clamping to CUDA:0.\n";
        std::cerr.flush();
        cuda_idx = 0;
    }
    return torch::Device(torch::kCUDA, (c10::DeviceIndex)cuda_idx);
#else
    (void)device_id;
    std::cerr << "[bridge] parse_device_id: CUDA libtorch headers not present; falling back to CPU.\n";
    std::cerr.flush();
    return torch::Device(torch::kCPU);
#endif
}

static int32_t device_to_id(const torch::Device& dev) {
    if (dev.is_cpu()) return 0;
    if (dev.is_cuda()) return 1 + (int32_t)dev.index();
    return -1;  // MPS or unknown, not a target
}

torch::Device get_best_device() {
    if (debug_cpu_only)
        return torch::Device(torch::kCPU);
    return best_device;
}

extern "C" void debug_cpu_only_mode(bool_t mode) {
    debug_cpu_only = mode;
    if (debug_cpu_only) {
        best_device = torch::Device(torch::kCPU);
    }
    std::cout << "Debug CPU only mode: " << (debug_cpu_only ? "ON" : "OFF") << std::endl;
    std::cout.flush();
}

extern "C" bool_t accelerator_available() {
    return (best_device.is_cuda() || best_device.is_mps());
}

torch::ScalarType get_best_dtype() {
    return best_dtype;
}

// Public device API.

extern "C" int32_t bridge_num_cuda_devices(void) {
#ifdef BRIDGE_HAS_CUDA
    if (!torch::hasCUDA()) return 0;
    return (int32_t)torch::cuda::device_count();
#else
    return 0;
#endif
}

extern "C" void bridge_set_default_device(int32_t device_id) {
    best_device = parse_device_id(device_id);
    std::cout << "[bridge] default device set to " << best_device << std::endl;
    std::cout.flush();
}

extern "C" int32_t bridge_get_default_device(void) {
    return device_to_id(best_device);
}

extern "C" void bridge_cuda_sync(int32_t device_id) {
#ifdef BRIDGE_HAS_CUDA
    if (!torch::hasCUDA()) return;
    c10::DeviceIndex idx;
    if (device_id <= 0) {
        // Sync the current device's stream (the task's own GPU inside a
        // coforall over GPUs). CPU mode is a no-op.
        auto cur = get_current_device();
        if (!cur.is_cuda()) return;
        idx = cur.index();
    } else {
        idx = (c10::DeviceIndex)(device_id - 1);
    }
    c10::cuda::getCurrentCUDAStream(idx).synchronize();
#else
    (void)device_id;
#endif
}

extern "C" int32_t bridge_tensor_device(bridge_tensor_t bt) {
    if (bt.impl == nullptr) return -1;
    return device_to_id(static_cast<const at::Tensor*>(bt.impl)->device());
}

// Thread-local device helpers. get_current_device() is the internal accessor
// used by every initializer below in place of the raw best_device, so a Chapel
// coforall over GPU IDs can put each task's tensors on its own CUDA device.

torch::Device get_current_device() {
    return tls_dev_set ? tls_dev : best_device;
}

extern "C" void bridge_set_thread_device(int32_t device_id) {
    tls_dev = parse_device_id(device_id);
    tls_dev_set = true;
}

extern "C" void bridge_clear_thread_device(void) {
    tls_dev_set = false;
}

extern "C" int32_t bridge_get_thread_device(void) {
    return tls_dev_set ? device_to_id(tls_dev) : -1;
}

extern "C" int32_t bridge_get_current_device(void) {
    return device_to_id(get_current_device());
}

// CUDA Graphs capture / replay.
// The handle holds the at::cuda::CUDAGraph object plus the CUDA stream captured
// on and its RAII stream guard. The guard must persist across capture_begin and
// capture_end (Chapel calls them as separate externs), so it is heap-allocated
// and owned by the holder.

#ifdef BRIDGE_HAS_CUDAGRAPH
struct BridgeGraphHolder {
    at::cuda::CUDAGraph graph;
    at::cuda::CUDAStream stream;
    std::unique_ptr<c10::cuda::CUDAStreamGuard> guard;
    BridgeGraphHolder()
        : stream(at::cuda::getStreamFromPool(/*isHighPriority=*/false)) {}
};
#endif

// Per-task CUDA stream push/pop for single-locale parallelism. Each coforall
// task pushes its own pool stream so its kernels run concurrently instead of
// serializing on the default stream. Returns an opaque owned CUDAStreamGuard*
// (null on CPU or no CUDA). The pushed stream is thread-local, so the caller
// must run its whole step on the same OS thread with no yield between push and
// pop. A ChAI training step is a straight sequence of extern calls, so it does.
extern "C" void* bridge_stream_push_from_pool(void) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (!torch::hasCUDA()) return nullptr;
    auto s = at::cuda::getStreamFromPool(/*isHighPriority=*/false);
    return static_cast<void*>(new c10::cuda::CUDAStreamGuard(s));
#else
    return nullptr;
#endif
}

extern "C" void bridge_stream_pop(void* g) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (g == nullptr) return;
    delete static_cast<c10::cuda::CUDAStreamGuard*>(g);
#else
    (void)g;
#endif
}

// Bounded stream pool. bridge_stream_push_from_pool gives each task its own
// stream, and each stream gets its own caching-allocator pool, so idle cached
// memory grows with the task count. Here task idx uses stream idx % num_streams
// from a fixed set. Fewer pools means less reserved memory, but only
// num_streams-way GPU concurrency (tasks sharing a stream serialize). The set is
// created once and reused for the life of the process.
#ifdef BRIDGE_HAS_CUDAGRAPH
static std::vector<at::cuda::CUDAStream>* g_bounded_streams = nullptr;
static std::mutex g_bounded_streams_mtx;
#endif

extern "C" void* bridge_stream_push_indexed(int32_t idx, int32_t num_streams) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (!torch::hasCUDA()) return nullptr;
    if (num_streams < 1) num_streams = 1;
    {
        std::lock_guard<std::mutex> lk(g_bounded_streams_mtx);
        if (g_bounded_streams == nullptr)
            g_bounded_streams = new std::vector<at::cuda::CUDAStream>();
        while (static_cast<int32_t>(g_bounded_streams->size()) < num_streams)
            g_bounded_streams->push_back(at::cuda::getStreamFromPool(/*isHighPriority=*/false));
    }
    auto s = (*g_bounded_streams)[idx % num_streams];
    return static_cast<void*>(new c10::cuda::CUDAStreamGuard(s));
#else
    (void)idx; (void)num_streams; return nullptr;
#endif
}

// Enable or disable autograd graph construction for the current thread, the
// counterpart of torch.no_grad() for inference. at::GradMode is thread-local,
// so set it inside each task's forward loop with no yield between set and use.
extern "C" void bridge_set_grad_enabled(bool_t enabled) {
    at::GradMode::set_enabled(enabled != 0);
}
extern "C" bool_t bridge_is_grad_enabled(void) {
    return at::GradMode::is_enabled() ? 1 : 0;
}

// Peak CUDA caching-allocator bytes for the current device: allocated (live
// tensor bytes) and reserved (pool bytes held by the allocator, including cached
// free blocks). reserved - allocated is caching, fragmentation and per-stream
// pool overhead; nvidia-smi total - reserved is the fixed CUDA context and
// library overhead.
extern "C" void bridge_cuda_memory_stats(int64_t* alloc_peak, int64_t* reserved_peak) {
    *alloc_peak = 0; *reserved_peak = 0;
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (torch::hasCUDA()) {
        c10::DeviceIndex dev = 0;
        auto d = get_current_device();
        if (d.is_cuda()) dev = d.index();
        auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(dev);
        *alloc_peak    = stats.allocated_bytes[0].peak;   // [0] = StatType::AGGREGATE
        *reserved_peak = stats.reserved_bytes[0].peak;
    }
#endif
}

extern "C" bridge_cuda_graph_t bridge_cuda_graph_create(void) {
    bridge_cuda_graph_t r;
    r.impl = nullptr;
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (!torch::hasCUDA()) {
        std::cerr << "[bridge] cuda_graph_create: CUDA not available\n";
        return r;
    }
    r.impl = static_cast<void*>(new BridgeGraphHolder());
#else
    std::cerr << "[bridge] cuda_graph_create: CUDA Graphs header not present\n";
#endif
    return r;
}

extern "C" void bridge_cuda_graph_destroy(bridge_cuda_graph_t g) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (g.impl == nullptr) return;
    delete static_cast<BridgeGraphHolder*>(g.impl);
#else
    (void)g;
#endif
}

// mode: 0 = cudaStreamCaptureModeGlobal (torch.cuda.graph's default),
//       1 = cudaStreamCaptureModeThreadLocal. Thread-local mode lets several
// Chapel tasks capture at once in one process (one DDP rank per GPU). In global
// mode one task's capture makes synchronizing calls on every other thread fail;
// separate PyTorch processes do not have this problem.
extern "C" void bridge_cuda_graph_capture_begin_mode(bridge_cuda_graph_t g, int32_t mode) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (g.impl == nullptr) return;
    auto* h = static_cast<BridgeGraphHolder*>(g.impl);
    // Sync the default stream so prior work finishes before switching streams.
    c10::cuda::getCurrentCUDAStream().synchronize();
    // Switch onto the dedicated capture stream and begin recording.
    h->guard = std::make_unique<c10::cuda::CUDAStreamGuard>(h->stream);
    h->graph.capture_begin({0, 0}, mode == 1 ? cudaStreamCaptureModeThreadLocal
                                             : cudaStreamCaptureModeGlobal);
#else
    (void)g; (void)mode;
#endif
}

extern "C" void bridge_cuda_graph_capture_begin(bridge_cuda_graph_t g) {
    bridge_cuda_graph_capture_begin_mode(g, 0);
}

extern "C" void bridge_cuda_graph_capture_end(bridge_cuda_graph_t g) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (g.impl == nullptr) return;
    auto* h = static_cast<BridgeGraphHolder*>(g.impl);
    h->graph.capture_end();
    // Release the stream guard so subsequent ops go back to the default stream.
    h->guard.reset();
#else
    (void)g;
#endif
}

extern "C" void bridge_cuda_graph_replay(bridge_cuda_graph_t g) {
#ifdef BRIDGE_HAS_CUDAGRAPH
    if (g.impl == nullptr) return;
    auto* h = static_cast<BridgeGraphHolder*>(g.impl);
    h->graph.replay();
#else
    (void)g;
#endif
}


// Persistent at::Tensor handles. torch_to_bridge does not copy tensor data; it
// heap-allocates an at::Tensor whose ownership is handed to Chapel via the
// opaque void* impl. Callers must free via free_bridge_tensor.

bridge_tensor_t torch_to_bridge(at::Tensor tensor) {
    bridge_tensor_t result;
    result.impl = static_cast<void*>(new at::Tensor(std::move(tensor)));
    result.was_freed = false;
    return result;
}

extern "C" void free_bridge_tensor(bridge_tensor_t bt) {
    if (bt.was_freed) {
        std::cerr << "Warning: Attempting to free a tensor that has already been freed." << std::endl;
        std::cerr.flush();
        return;
    }
    if (bt.impl == nullptr) {
        std::cerr << "Warning: Attempting to free a tensor with a null impl." << std::endl;
        std::cerr.flush();
        return;
    }
    delete static_cast<at::Tensor*>(bt.impl);
    // bt is passed by value, so setting bt.was_freed here would not reach the
    // caller. Chapel-side BridgeTensor.deinit updates the flag; raw extern
    // callers must track their own.
}

extern "C" void free_model(bridge_pt_model_t m) {
    if (m.pt_module == nullptr) {
        std::cerr << "Warning: Attempting to free a model with a null pt_module." << std::endl;
        std::cerr.flush();
        return;
    }
    delete static_cast<torch::jit::Module*>(m.pt_module);
}

// Non-owning reference accessors. The returned at::Tensor& aliases the storage
// owned by bt; do not retain it past bt's lifetime.
at::Tensor& bridge_to_torch(bridge_tensor_t& bt) {
    return *static_cast<at::Tensor*>(bt.impl);
}

const at::Tensor& bridge_to_torch(const bridge_tensor_t& bt) {
    return *static_cast<const at::Tensor*>(bt.impl);
}

extern "C" bridge_tensor_t bridge_from_blob(
    const float32_t* data,
    const uint32_t* sizes,
    uint32_t dim,
    bool_t requires_grad
) {
    std::vector<int64_t> sizes_vec(sizes, sizes + dim);
    // from_blob does not take ownership of the underlying buffer. The buffer is
    // owned by Chapel and must outlive the tensor, or the caller must materialize
    // out via bridge_tensor_copy_out before releasing it. The resulting tensor
    // is a leaf, suitable for set_requires_grad.
    auto view = torch::from_blob(
        const_cast<float32_t*>(data),
        sizes_vec,
        torch::TensorOptions().dtype(torch::kFloat32)
    );
    // Materialize on the current device (thread-local override or process-wide
    // best_device). A from_blob view aliases the Chapel buffer, and using a CPU
    // view in a CUDA op throws "expected all tensors on same device". CPU mode
    // stays zero-copy.
    auto cur = get_current_device();
    at::Tensor t = cur.is_cpu()
        ? view
        : view.to(cur, /*non_blocking=*/false, /*copy=*/true);
    if (requires_grad) {
        t.set_requires_grad(true);
    }
    return torch_to_bridge(std::move(t));
}

extern "C" uint32_t bridge_tensor_dim(bridge_tensor_t bt) {
    if (bt.impl == nullptr) return 0;
    return static_cast<uint32_t>(
        static_cast<at::Tensor*>(bt.impl)->dim()
    );
}

extern "C" void bridge_tensor_sizes(bridge_tensor_t bt, uint32_t* out_sizes) {
    if (bt.impl == nullptr || out_sizes == nullptr) return;
    const at::Tensor& t = *static_cast<at::Tensor*>(bt.impl);
    for (int64_t i = 0; i < t.dim(); ++i) {
        out_sizes[i] = static_cast<uint32_t>(t.size(i));
    }
}

extern "C" void bridge_tensor_copy_out(bridge_tensor_t bt, float32_t* dst) {
    if (bt.impl == nullptr || dst == nullptr) return;
    at::Tensor t = static_cast<at::Tensor*>(bt.impl)
                     ->contiguous()
                     .to(torch::kCPU, torch::kFloat32, /*non_blocking=*/false, /*copy=*/false);
    std::memcpy(dst, t.const_data_ptr<float32_t>(), sizeof(float32_t) * t.numel());
}

extern "C" float32_t* unsafe(const float32_t* arr) {
    return const_cast<float32_t*>(arr);
}

std::vector<char> get_the_bytes(std::string filename) {
    std::ifstream input(filename, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)),(std::istreambuf_iterator<char>()));
    input.close();
    return bytes;
}

extern "C" bridge_tensor_t load_tensor_from_file(const uint8_t* file_path) {
    // // Load the tensor from a file
    // torch::Tensor tensor;
    // torch::load(tensor,file_path);

    // std::cout << "Tensor loaded from file: " << tensor.sizes() << std::endl;

    std::string fp(reinterpret_cast<const char*>(file_path));
    std::vector<char> f = get_the_bytes(fp);
    torch::IValue x = torch::pickle_load(f);
    at::Tensor t = x.toTensor();
    std::cout << "Tensor loaded from file: " << t.sizes() << std::endl;
    std::cout.flush();
    return torch_to_bridge(t);
}

extern "C" bridge_tensor_t load_tensor_dict_from_file(const uint8_t* file_path,const uint8_t* tensor_key) {
    std::string fp(reinterpret_cast<const char*>(file_path));
    std::string tk(reinterpret_cast<const char*>(tensor_key));

    torch::jit::script::Module container = torch::jit::load(fp);
    torch::Tensor tensor = container.attr(tk).toTensor();

    return torch_to_bridge(tensor);

}

extern "C" bridge_tensor_t load_run_model(const uint8_t* model_path, bridge_tensor_t input) {
    auto t_input = bridge_to_torch(input);
    std::string mp(reinterpret_cast<const char*>(model_path));

    std::cout << "Loading model from path: " << mp << std::endl;
    std::cout.flush();


    torch::jit::Module module;
    try
    {
        // Deserialize the ScriptModule from a file using torch::jit::load().
        module = torch::jit::load(mp);
    }
    catch (const c10::Error& e)
    {
        std::cerr << "error loading the model\n" << e.msg();
        // std::system("pause");
    }

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(t_input);

    auto output = module.forward(inputs).toTensor();

    std::cout << "Model output: " << output.sizes() << std::endl;
    return torch_to_bridge(output);
}




extern "C" bridge_pt_model_t load_model(const uint8_t* model_path) {

    std::cout << "Begin loading model from path: " << model_path << std::endl;
    std::cout.flush();
    std::string path(reinterpret_cast<const char*>(model_path));
    std::cout << "Loading model from path: " << path << std::endl;
    std::cout.flush();

    try {
        auto* module = new torch::jit::Module(torch::jit::load(path));
        module->to(best_device,best_dtype,false);
        module->eval();
        std::cout << "Model loaded successfully!" << std::endl;
        std::cout.flush();
        return { static_cast<void*>(module) };
    } catch (const c10::Error& e) {
        std::cerr << "error loading the model\n" << e.msg();
        std::cout << "error loading the model\n" << e.msg();
        std::cout.flush();
        std::cerr.flush();
    }
    std::cout << "Model loading failed!" << std::endl;
    std::cout.flush();

    return { nullptr };
}



extern "C" bridge_tensor_t model_forward(bridge_pt_model_t model, bridge_tensor_t input) {
    const at::Tensor& t_in = bridge_to_torch(input);
    auto tn_mps = t_in.to(best_device, best_dtype, /*non_blocking=*/false, /*copy=*/false);
    auto tn = tn_mps.permute({2, 0, 1}).unsqueeze(0).contiguous();

    std::vector<torch::jit::IValue> ins;
    ins.push_back(tn);

    auto* module = static_cast<torch::jit::Module*>(model.pt_module);
    auto o = module->forward(ins).toTensor();
    // auto tn_out = o.squeeze(0).permute({1, 2, 0}).contiguous();
    auto tn_out = o.squeeze(0).contiguous().permute({1, 2, 0}).contiguous();

    auto tn_out_cpu = tn_out.to(torch::kCPU,torch::kFloat32,false,false);

    return torch_to_bridge(tn_out_cpu);

}

// std::tuple<uint64_t, uint64_t> get_cpu_frame_size(uint64_t width, uint64_t height, float32_t scale_factor) {
//     // if (best_device == torch::kMPS || best_device == torch::kCUDA)
//     if (accelerator_available())
//         return std::make_tuple(width, height);
//     uint64_t new_width = static_cast<uint64_t>(width * scale_factor);
//     uint64_t new_height = static_cast<uint64_t>(height * scale_factor);
//     return std::make_tuple(new_width, new_height);
// }

// extern "C" uint64_t get_cpu_frame_width(uint64_t width,float32_t scale_factor) {
//     return std::get<0>(get_cpu_frame_size(width, 0, scale_factor));
// }
// extern "C" uint64_t get_cpu_frame_height(uint64_t height,float32_t scale_factor) {
//     return std::get<1>(get_cpu_frame_size(0, height, scale_factor));
// }


extern "C" void hello_world(void) {
    std::cout << "Hello from C++!" << std::endl;
    std::cout.flush();
}

extern "C" bridge_tensor_t increment3(bridge_tensor_t arr) {
    auto t = bridge_to_torch(arr);
    // Increment the tensor
    auto incremented_tensor = t + 1;

    return torch_to_bridge(incremented_tensor);
}

extern "C" bridge_tensor_t convolve2d(
    bridge_tensor_t input,
    bridge_tensor_t kernel,
    bridge_tensor_t bias,
    int stride,
    int padding
) {
    auto t_input = bridge_to_torch(input);
    auto t_kernel = bridge_to_torch(kernel);
    auto t_bias = bridge_to_torch(bias);
    auto output = torch::conv2d(t_input, t_kernel, t_bias, stride, padding);
    return torch_to_bridge(output);
}

extern "C" bridge_tensor_t conv2d(
    bridge_tensor_t input,
    bridge_tensor_t kernel,
    bridge_tensor_t bias,
    int stride,
    int padding
) {
    auto t_input = bridge_to_torch(input);
    auto t_kernel = bridge_to_torch(kernel);
    // NULL-bias tolerant. ResNet/AlexNet use bias-free convolutions (bias folded
    // into the following BatchNorm). An undefined at::Tensor passed as bias makes
    // torch::conv2d skip the bias add.
    at::Tensor t_bias;
    if (bias.impl != nullptr) t_bias = bridge_to_torch(bias);
    auto output = torch::conv2d(t_input, t_kernel, t_bias, stride, padding);
    return torch_to_bridge(output);
}

extern "C" bridge_tensor_t matmul(bridge_tensor_t a, bridge_tensor_t b) {
    auto t_a = bridge_to_torch(a);
    auto t_b = bridge_to_torch(b);

    // std::cout << "Input A shape: " << t_a.sizes() << std::endl;
    // std::cout << "Input B shape: " << t_b.sizes() << std::endl;
    // std::cout.flush();

    auto output = torch::matmul(t_a, t_b);

    // std::cout << "Input A shape: " << t_a.sizes() << std::endl;
    // std::cout << "Input B shape: " << t_b.sizes() << std::endl;
    // std::cout << "Input A: " << t_a.sum() << std::endl;
    // std::cout << "Input B: " << t_b.sum() << std::endl;
    // // std::cout << "Input B: " << t_b << std::endl;
    // std::cout << "Output shape: " << output.sizes() << std::endl;
    // std::cout << "Output sum: " << output.sum() << std::endl;
    // std::cout.flush();
    // printf("Hello from matmul!\n");
    return torch_to_bridge(output);

    // auto output_copy = output.clone();
    // std::cout << "Output copy shape: " << output_copy.sizes() << std::endl;
    // std::cout.flush();

    // auto bt = torch_to_bridge(output_copy);
    // std::cout << "Bridge tensor sizes: " << bt.sizes << std::endl;
    // std::cout << "Bridge tensor dim: " << bt.dim << std::endl;

    // std::cout.flush();

    // return bt;
}

extern "C" bridge_tensor_t max_pool2d(
    bridge_tensor_t input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    auto t_input = bridge_to_torch(input);
    auto output = torch::max_pool2d(t_input, kernel_size, stride, padding);
    return torch_to_bridge(output);
}

extern "C" bridge_tensor_t resize(
    bridge_tensor_t input,
    int height,
    int width
) {
    auto image = bridge_to_torch(input);

    // auto output = resize_tensor_last2(image, height, width);
    
    // at::Tensor output = at::upsample_bilinear2d(t_input.unsqueeze(0), {height, width}, false);
    if (image.dim() == 3) {
        auto output = torch::nn::functional::interpolate(
            image.unsqueeze(0),
            torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>({ height, width }))
            .mode(torch::kBilinear)
            .align_corners(false)
        ).squeeze(0);
        return torch_to_bridge(output);
    } else if (image.dim() == 4) {
        auto output = torch::nn::functional::interpolate(
            image,
            torch::nn::functional::InterpolateFuncOptions()
            .size(std::vector<int64_t>({ height, width }))
            .mode(torch::kBilinear)
            .align_corners(false)
        );
        return torch_to_bridge(output);
    } else {
        std::cerr << "Unsupported tensor dimension: " << image.dim() << std::endl;
        std::cerr.flush();
        std::cout << "Unsupported tensor dimension: " << image.dim() << std::endl;
        std::cout.flush();
        // Return a fresh handle wrapping the same storage (refcount-shared).
        // Returning `input` directly would be a double-free hazard: the caller
        // already owns input's at::Tensor* and would receive a second handle to it.
        return torch_to_bridge(image);
    }
}

extern "C" bridge_tensor_t imagenet_normalize(bridge_tensor_t input) {
    auto t_input = bridge_to_torch(input);
    torch::Tensor image = t_input; //.to(torch::kFloat32);// / 255.0;

    static const std::vector<float> kMean{0.485, 0.456, 0.406};
    static const std::vector<float> kStd {0.229, 0.224, 0.225};
    auto opts = image.options();
    auto mean = torch::tensor(kMean).reshape({3, 1, 1});  // (3,1,1)
    auto std  = torch::tensor(kStd).reshape({3, 1, 1});

    if (image.dim() == 4) {
        mean = mean.unsqueeze(0); // (1,3,1,1)
        std = std.unsqueeze(0);
    }

    auto output = (image - mean) / std;
    return torch_to_bridge(output);
}


extern "C" bridge_tensor_t add_two_arrays(bridge_tensor_t a, bridge_tensor_t b) {
    torch::Tensor t_a = bridge_to_torch(a);
    torch::Tensor t_b = bridge_to_torch(b);

    torch::Tensor output = t_a + t_b;

    return torch_to_bridge(output);
}

// extern "C" bridge_tensor_t capture_webcam_bridge(int cam_index) {
//     torch::Tensor image = capture_webcam(cam_index);
//     return torch_to_bridge(image);
// }



// extern "C"


//  
// extern "C" bridge_tensor_t conv2d(
//     bridge_tensor_t input,
//     bridge_tensor_t kernel,
//     nil_scalar_tensor_t bias,
//     nil_scalar_tensor_t stride,
//     nil_scalar_tensor_t padding
// ) {
//     namespace F = torch::nn::functional;
//     F::conv2d(input, kernel, F::Conv2dFuncOptions().stride(1));
// }


extern "C" int baz(void) {
    printf("Hello from baz!\n");
    auto x = torch::randn({5, 3});
    return x.size(0);
}


extern "C" void wrHello(void) {
    printf("Hello from wrHello!\n");
}


extern "C" void wrHelloTorch(void) {
    printf("Hello from wrHelloTorch!\n");
    // auto t = torch::ones({2, 3});
    // std::cout << t << std::endl;
}




extern "C" void increment(float* arr, int* sizes, int dim, float* output) {
    // Convert sizes to std::vector<int64_t>
    std::vector<int64_t> sizes_vec(sizes, sizes + dim);
    auto shape = at::IntArrayRef(sizes_vec);
    auto t = torch::from_blob(arr, shape, torch::kFloat);

    // // Increment the tensor
    // auto incremented_tensor = t + 1;

    // // Store the incremented tensor in the output array
    // storeTensor(incremented_tensor, output);

    auto incremented_tensor = torch::from_blob(output, shape, torch::kFloat);
    incremented_tensor.copy_(t + 1);
}

extern "C" bridge_tensor_t increment2(float* arr, int* sizes, int dim) {
    // Convert sizes to std::vector<int64_t>
    std::vector<int64_t> sizes_vec(sizes, sizes + dim);
    auto shape = at::IntArrayRef(sizes_vec);
    auto t = torch::from_blob(arr, shape, torch::kFloat);

    // // Increment the tensor
    // auto incremented_tensor = t + 1;

    // // Store the incremented tensor in the output array
    // storeTensor(incremented_tensor, output);

    auto incremented_tensor = t + 1;

    return torch_to_bridge(incremented_tensor);
}


extern "C" float sumArray(float* arr, int* sizes, int dim) {
    // Convert sizes to std::vector<int64_t>

    printf("sumArray called with arr: %p, sizes: %p, dim: %d\n", arr, sizes, dim);

    std::vector<int64_t> sizes_vec(sizes, sizes + dim);
    std::cout << sizes_vec << std::endl;

    auto shape = at::IntArrayRef(sizes_vec);
    std::cout << shape << std::endl;

    auto t = torch::from_blob(arr, shape, torch::kFloat);
    std::cout << t << std::endl;

    return t.sum().item<float>();

    // return 0.0f;

    // float sum = 0.0f;
    // for (int i = 0; i < size; ++i) {
    //     sum += arr[i];
    // }
    // return sum;
    // const std::vector<int64_t> sizes_vec(sizes, dim);
    // auto shape = at::IntArrayRef(sizes_vec);

    // auto t = torch::from_blob(arr, shape, torch::kFloat);
    // return t.sum().item<float>();
}


extern "C" void split_loop(int64_t idx, int64_t n) {
    for (int i = 0; i < n; ++i) {
        std::cout << "idx(" << idx << "," << n << ") = " << i << std::endl;
        std::cout.flush();
    }
}

extern "C" void split_loop_filler(int64_t n,int64_t* ret) {
    for (int i = 0; i < n; ++i) {
        *ret = i;
        std::this_thread::sleep_for(std::chrono::seconds(0));
    }
}



// cv::VideoCapture open_camera(int cam_index) {
//     cv::VideoCapture cap(cam_index, cv::CAP_AVFOUNDATION);
//     if (!cap.isOpened()) {
//         std::cerr << "Could not open camera index " << cam_index << std::endl;
//         return cv::VideoCapture();
//     }
//     cap.set(cv::CAP_PROP_BUFFERSIZE, 1); // minimal internal buffering
//     cap.set(cv::CAP_PROP_FPS, 60);       // request higher FPS if possible
//     return cap;
// }


// extern "C" void show_webcam(void) {
//     cv::VideoCapture cap;
//     cap = open_camera(0);

//     cv::Mat frame_bgr;

//     while (true) {
//         if (!cap.read(frame_bgr) || frame_bgr.empty()) {
//             std::cerr << "[WARN] Empty frame, exiting" << std::endl;
//             break;
//         }

//         cv::imshow("webcam", frame_bgr);

//         if (cv::waitKey(1) == 27) { // ESC key
//             break;
//         }
//     }


// Simple activation function defs

def_bridge_simple(gelu);

def_bridge_simple(logsigmoid);

def_bridge_simple(mish);

def_bridge_simple(relu);

def_bridge_simple(relu6);

def_bridge_simple(selu);

def_bridge_simple(silu);

def_bridge_simple(softsign);

def_bridge_simple(tanhshrink);


// More complex activation functions with scary parameters

extern "C" bridge_tensor_t rrelu(
    bridge_tensor_t input,
    float lower,
    float upper,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::rrelu(t_input,
        tnf::RReLUFuncOptions()
            .lower(lower)
            .upper(upper)
            .training(training));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t hardshrink(
    bridge_tensor_t input,
    float lambda
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::hardshrink(t_input,
        tnf::HardshrinkFuncOptions()
            .lambda(lambda));
    
    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t hardtanh(
    bridge_tensor_t input,
    float min_val,
    float max_val
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::hardtanh(t_input,
        tnf::HardtanhFuncOptions()
            .min_val(min_val)
            .max_val(max_val));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t elu(
    bridge_tensor_t input,
    float alpha
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::elu(t_input,
        tnf::ELUFuncOptions()
            .alpha(alpha));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t softplus(
    bridge_tensor_t input,
    float beta,
    float threshold
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::softplus(t_input,
        tnf::SoftplusFuncOptions()
            .beta(beta)
            .threshold(threshold));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t threshold(
    bridge_tensor_t input,
    float threshold,
    float value
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::threshold(t_input,tnf::ThresholdFuncOptions(threshold,value));
    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t celu(
    bridge_tensor_t input,
    float alpha
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::celu(t_input,
        tnf::CELUFuncOptions()
            .alpha(alpha));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t leaky_relu(
    bridge_tensor_t input,
    float negative_slope
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::leaky_relu(t_input,
        tnf::LeakyReLUFuncOptions()
            .negative_slope(negative_slope));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t softshrink(
    bridge_tensor_t input,
    float lambda
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::softshrink(t_input,
        tnf::SoftshrinkFuncOptions(lambda));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t softmax(
    bridge_tensor_t input,
    std::int64_t dim
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::softmax(t_input,
        tnf::SoftmaxFuncOptions(dim));
    
    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t softmin(
    bridge_tensor_t input,
    std::int64_t dim
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::softmin(t_input,
        tnf::SoftminFuncOptions(dim));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t dropout(
    bridge_tensor_t input,
    double p,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::dropout(t_input,
        tnf::DropoutFuncOptions()
            .p(p)
            .training(training));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t alpha_dropout(
    bridge_tensor_t input,
    double p,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::alpha_dropout(t_input,
        tnf::AlphaDropoutFuncOptions()
            .p(p)
            .training(training));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t feature_alpha_dropout(
    bridge_tensor_t input,
    double p,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::feature_alpha_dropout(t_input,
        tnf::FeatureAlphaDropoutFuncOptions()
            .p(p)
            .training(training));

    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t dropout2d(
    bridge_tensor_t input,
    double p,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::dropout2d(t_input,
        tnf::Dropout2dFuncOptions()
            .p(p)
            .training(training));
    
    return torch_to_bridge(t_output);
}


extern "C" bridge_tensor_t dropout3d(
    bridge_tensor_t input,
    double p,
    bool training
) {
    auto t_input = bridge_to_torch(input);
    auto t_output = tnf::dropout3d(t_input,
        tnf::Dropout3dFuncOptions()
            .p(p)
            .training(training));

    return torch_to_bridge(t_output);
}

// Transformer primitives, shape ops, reductions, elementwise, and
// autograd-friendly construction. All ops produce owned at::Tensor handles
// via torch_to_bridge.

// Construction

extern "C" bridge_tensor_t bridge_from_blob_int64(
    const int64_t* data,
    const uint32_t* sizes,
    uint32_t dim
) {
    std::vector<int64_t> sizes_vec(sizes, sizes + dim);
    auto view = torch::from_blob(
        const_cast<int64_t*>(data),
        sizes_vec,
        torch::TensorOptions().dtype(torch::kInt64)
    );
    // Materialize onto the current device (thread-local override or process-wide
    // best_device), cloning on the CPU path too. `torch::from_blob` is a
    // non-owning view over the Chapel buffer; returning that view on CPU would
    // let a caller passing a local/temporary index buffer (e.g. the .npy/.bin
    // loaders, or randIndices) alias freed memory, giving garbage indices and
    // embedding index-out-of-range. The GPU path copies.
    auto cur = get_current_device();
    at::Tensor t = cur.is_cpu()
        ? view.clone()
        : view.to(cur, /*non_blocking=*/false, /*copy=*/true);
    return torch_to_bridge(std::move(t));
}

// Embedding

extern "C" bridge_tensor_t bridge_embedding(
    bridge_tensor_t weight,
    bridge_tensor_t indices,
    int64_t padding_idx
) {
    const at::Tensor& w = bridge_to_torch(weight);
    const at::Tensor& idx = bridge_to_torch(indices);
    // torch::embedding signature: (weight, indices, padding_idx, scale_grad_by_freq, sparse)
    auto out = torch::embedding(w, idx, padding_idx, /*scale_grad_by_freq=*/false, /*sparse=*/false);
    return torch_to_bridge(std::move(out));
}

// LayerNorm

extern "C" bridge_tensor_t bridge_layer_norm(
    bridge_tensor_t input,
    const uint32_t* normalized_shape,
    uint32_t normalized_dim,
    bridge_tensor_t weight,
    bridge_tensor_t bias,
    double eps
) {
    const at::Tensor& x = bridge_to_torch(input);
    std::vector<int64_t> ns(normalized_shape, normalized_shape + normalized_dim);

    c10::optional<at::Tensor> w_opt;
    c10::optional<at::Tensor> b_opt;
    if (weight.impl != nullptr) w_opt = bridge_to_torch(weight);
    if (bias.impl != nullptr)   b_opt = bridge_to_torch(bias);

    auto out = torch::layer_norm(x, ns, w_opt, b_opt, eps, /*cudnn_enabled=*/false);
    return torch_to_bridge(std::move(out));
}

// Shape ops

extern "C" bridge_tensor_t bridge_transpose(bridge_tensor_t input, int64_t dim0, int64_t dim1) {
    return torch_to_bridge(bridge_to_torch(input).transpose(dim0, dim1));
}

extern "C" bridge_tensor_t bridge_permute(bridge_tensor_t input, const int64_t* dims, uint32_t ndims) {
    std::vector<int64_t> d(dims, dims + ndims);
    return torch_to_bridge(bridge_to_torch(input).permute(d));
}

extern "C" bridge_tensor_t bridge_reshape(bridge_tensor_t input, const int64_t* sizes, uint32_t ndims) {
    std::vector<int64_t> s(sizes, sizes + ndims);
    return torch_to_bridge(bridge_to_torch(input).reshape(s));
}

extern "C" bridge_tensor_t bridge_view(bridge_tensor_t input, const int64_t* sizes, uint32_t ndims) {
    std::vector<int64_t> s(sizes, sizes + ndims);
    // .view requires contiguous; fall back to reshape semantically.
    const at::Tensor& t = bridge_to_torch(input);
    return torch_to_bridge(t.is_contiguous() ? t.view(s) : t.reshape(s));
}

extern "C" bridge_tensor_t bridge_slice(bridge_tensor_t input, int64_t dim, int64_t start, int64_t end, int64_t step) {
    return torch_to_bridge(bridge_to_torch(input).slice(dim, start, end, step));
}

extern "C" bridge_tensor_t bridge_unsqueeze(bridge_tensor_t input, int64_t dim) {
    return torch_to_bridge(bridge_to_torch(input).unsqueeze(dim));
}

extern "C" bridge_tensor_t bridge_squeeze(bridge_tensor_t input, int64_t dim) {
    return torch_to_bridge(bridge_to_torch(input).squeeze(dim));
}

extern "C" bridge_tensor_t bridge_contiguous(bridge_tensor_t input) {
    return torch_to_bridge(bridge_to_torch(input).contiguous());
}

// Reductions

extern "C" bridge_tensor_t bridge_sum_dim(bridge_tensor_t input, int64_t dim, bool keepdim) {
    return torch_to_bridge(bridge_to_torch(input).sum(dim, keepdim));
}

extern "C" bridge_tensor_t bridge_mean_dim(bridge_tensor_t input, int64_t dim, bool keepdim) {
    return torch_to_bridge(bridge_to_torch(input).mean(dim, keepdim));
}

extern "C" bridge_tensor_t bridge_var_dim(bridge_tensor_t input, int64_t dim, bool unbiased, bool keepdim) {
    return torch_to_bridge(bridge_to_torch(input).var(dim, unbiased, keepdim));
}

extern "C" bridge_tensor_t bridge_sum_all(bridge_tensor_t input) {
    return torch_to_bridge(bridge_to_torch(input).sum());
}

extern "C" bridge_tensor_t bridge_mean_all(bridge_tensor_t input) {
    return torch_to_bridge(bridge_to_torch(input).mean());
}

// Elementwise binary

extern "C" bridge_tensor_t bridge_mul(bridge_tensor_t a, bridge_tensor_t b) {
    return torch_to_bridge(bridge_to_torch(a) * bridge_to_torch(b));
}

extern "C" bridge_tensor_t bridge_div(bridge_tensor_t a, bridge_tensor_t b) {
    return torch_to_bridge(bridge_to_torch(a) / bridge_to_torch(b));
}

extern "C" bridge_tensor_t bridge_sub(bridge_tensor_t a, bridge_tensor_t b) {
    return torch_to_bridge(bridge_to_torch(a) - bridge_to_torch(b));
}

// Elementwise scalar

extern "C" bridge_tensor_t bridge_mul_scalar(bridge_tensor_t a, double s) {
    return torch_to_bridge(bridge_to_torch(a) * s);
}

extern "C" bridge_tensor_t bridge_add_scalar(bridge_tensor_t a, double s) {
    return torch_to_bridge(bridge_to_torch(a) + s);
}

extern "C" bridge_tensor_t bridge_div_scalar(bridge_tensor_t a, double s) {
    return torch_to_bridge(bridge_to_torch(a) / s);
}

extern "C" bridge_tensor_t bridge_pow_scalar(bridge_tensor_t a, double s) {
    return torch_to_bridge(bridge_to_torch(a).pow(s));
}

// Elementwise unary math

extern "C" bridge_tensor_t bridge_exp(bridge_tensor_t a) {
    return torch_to_bridge(bridge_to_torch(a).exp());
}

extern "C" bridge_tensor_t bridge_log(bridge_tensor_t a) {
    return torch_to_bridge(bridge_to_torch(a).log());
}

extern "C" bridge_tensor_t bridge_sqrt(bridge_tensor_t a) {
    return torch_to_bridge(bridge_to_torch(a).sqrt());
}

extern "C" bridge_tensor_t bridge_neg(bridge_tensor_t a) {
    return torch_to_bridge(-bridge_to_torch(a));
}

// Linear

extern "C" bridge_tensor_t bridge_linear(
    bridge_tensor_t input,
    bridge_tensor_t weight,
    bridge_tensor_t bias
) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& w = bridge_to_torch(weight);
    if (bias.impl != nullptr) {
        const at::Tensor& b = bridge_to_torch(bias);
        return torch_to_bridge(torch::nn::functional::linear(x, w, b));
    }
    return torch_to_bridge(torch::nn::functional::linear(x, w));
}

// Scaled dot product attention

extern "C" bridge_tensor_t bridge_scaled_dot_product_attention(
    bridge_tensor_t query,
    bridge_tensor_t key,
    bridge_tensor_t value,
    bridge_tensor_t attn_mask,
    double dropout_p,
    bool is_causal
) {
    const at::Tensor& q = bridge_to_torch(query);
    const at::Tensor& k = bridge_to_torch(key);
    const at::Tensor& v = bridge_to_torch(value);
    c10::optional<at::Tensor> mask;
    if (attn_mask.impl != nullptr) mask = bridge_to_torch(attn_mask);
    auto out = at::scaled_dot_product_attention(
        q, k, v, mask, dropout_p, is_causal,
        /*scale=*/c10::nullopt,
        /*enable_gqa=*/false
    );
    return torch_to_bridge(std::move(out));
}

// Autograd, optimizer, loss.

extern "C" void bridge_set_requires_grad(bridge_tensor_t bt, bool_t requires_grad) {
    if (bt.impl == nullptr) return;
    static_cast<at::Tensor*>(bt.impl)->set_requires_grad((bool)requires_grad);
}

extern "C" bool_t bridge_requires_grad(bridge_tensor_t bt) {
    if (bt.impl == nullptr) return 0;
    return (bool_t)static_cast<at::Tensor*>(bt.impl)->requires_grad();
}

extern "C" void bridge_backward(bridge_tensor_t loss, bool_t retain_graph) {
    if (loss.impl == nullptr) return;
    at::Tensor& t = *static_cast<at::Tensor*>(loss.impl);
    t.backward({}, /*retain_graph=*/(bool)retain_graph, /*create_graph=*/false);
}

extern "C" bridge_tensor_t bridge_get_grad(bridge_tensor_t bt) {
    bridge_tensor_t out;
    out.impl = nullptr;
    out.was_freed = false;
    if (bt.impl == nullptr) return out;
    const at::Tensor& t = *static_cast<at::Tensor*>(bt.impl);
    if (!t.grad().defined()) return out;
    // Return a refcount-shared handle to the grad.
    out.impl = static_cast<void*>(new at::Tensor(t.grad()));
    return out;
}

extern "C" void bridge_zero_grad(bridge_tensor_t bt) {
    if (bt.impl == nullptr) return;
    at::Tensor& t = *static_cast<at::Tensor*>(bt.impl);
    auto g = t.mutable_grad();
    if (g.defined()) {
        g.zero_();
    }
}

extern "C" bridge_tensor_t bridge_detach(bridge_tensor_t bt) {
    if (bt.impl == nullptr) {
        bridge_tensor_t out{nullptr, false};
        return out;
    }
    return torch_to_bridge(static_cast<at::Tensor*>(bt.impl)->detach());
}

// Optimizers

static std::vector<at::Tensor> build_param_vec(const bridge_tensor_t* params, uint32_t n) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (params[i].impl == nullptr) continue;
        v.push_back(*static_cast<at::Tensor*>(params[i].impl));
    }
    return v;
}

extern "C" bridge_optimizer_t bridge_adam_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay
) {
    auto vec = build_param_vec(params, num_params);
    auto opts = torch::optim::AdamOptions(lr)
                    .betas(std::make_tuple(beta1, beta2))
                    .eps(eps)
                    .weight_decay(weight_decay);
    auto* opt = new torch::optim::Adam(std::move(vec), opts);
    bridge_optimizer_t out;
    out.impl = static_cast<void*>(opt);
    return out;
}

extern "C" bridge_optimizer_t bridge_sgd_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double momentum,
    double dampening,
    double weight_decay,
    bool_t nesterov
) {
    auto vec = build_param_vec(params, num_params);
    auto opts = torch::optim::SGDOptions(lr)
                    .momentum(momentum)
                    .dampening(dampening)
                    .weight_decay(weight_decay)
                    .nesterov((bool)nesterov);
    auto* opt = new torch::optim::SGD(std::move(vec), opts);
    bridge_optimizer_t out;
    out.impl = static_cast<void*>(opt);
    return out;
}

extern "C" void bridge_optimizer_step(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    static_cast<torch::optim::Optimizer*>(opt.impl)->step();
}

extern "C" void bridge_optimizer_zero_grad(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    static_cast<torch::optim::Optimizer*>(opt.impl)->zero_grad();
}

extern "C" void free_optimizer(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    delete static_cast<torch::optim::Optimizer*>(opt.impl);
}

// Fused (multi-tensor) Adam.
// torch::optim::Adam (the C++ frontend) is per-tensor: its step() loops over
// parameters and launches a handful of kernels for each one. PyTorch's Python
// Adam defaults to multi-tensor (foreach) kernels and can opt into the
// fully-fused single-kernel path via fused=True. This optimizer calls
// at::_fused_adam_ once over all parameters, as
// torch.optim.Adam(fused=True).step() does, so it is numerically identical to
// PyTorch's fused optimizer.
struct BridgeFusedAdam {
    std::vector<at::Tensor> params;       // updated in place
    std::vector<at::Tensor> exp_avgs;     // m
    std::vector<at::Tensor> exp_avg_sqs;  // v
    std::vector<at::Tensor> state_steps;  // scalar float tensor per param (device)
    double lr, beta1, beta2, eps, weight_decay;
};

extern "C" bridge_optimizer_t bridge_fused_adam_create(
    const bridge_tensor_t* params,
    uint32_t num_params,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay
) {
    auto* st = new BridgeFusedAdam();
    st->lr = lr; st->beta1 = beta1; st->beta2 = beta2;
    st->eps = eps; st->weight_decay = weight_decay;
    for (uint32_t i = 0; i < num_params; ++i) {
        if (params[i].impl == nullptr) continue;
        at::Tensor p = *static_cast<at::Tensor*>(params[i].impl);
        st->params.push_back(p);
        st->exp_avgs.push_back(at::zeros_like(p));
        st->exp_avg_sqs.push_back(at::zeros_like(p));
        // Per-param step counter on the param's device, float32 as the fused
        // kernel expects. bridge_fused_adam_step increments it before each call.
        st->state_steps.push_back(at::zeros({}, p.options().dtype(at::kFloat)));
    }
    bridge_optimizer_t out;
    out.impl = static_cast<void*>(st);
    return out;
}

extern "C" void bridge_fused_adam_step(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    auto* st = static_cast<BridgeFusedAdam*>(opt.impl);
    // Gather only params that have a gradient this step; keep the
    // m/v/step lists aligned with that subset (a null grad in the TensorList
    // would crash the kernel).
    std::vector<at::Tensor> ps, gs, ms, vs, ss;
    ps.reserve(st->params.size()); gs.reserve(st->params.size());
    ms.reserve(st->params.size()); vs.reserve(st->params.size());
    ss.reserve(st->params.size());
    for (size_t i = 0; i < st->params.size(); ++i) {
        at::Tensor g = st->params[i].grad();
        if (!g.defined()) continue;
        ps.push_back(st->params[i]);
        gs.push_back(g);
        ms.push_back(st->exp_avgs[i]);
        vs.push_back(st->exp_avg_sqs[i]);
        ss.push_back(st->state_steps[i]);
    }
    if (ps.empty()) return;
    std::vector<at::Tensor> max_exp_avg_sqs;  // empty: amsgrad=false
    // at::_fused_adam_ reads but does not increment state_steps (the schema
    // marks it read-only). PyTorch's _fused_adam increments first via
    // _foreach_add_(state_steps, 1); replicate that or bias_correction1 is 0
    // on the first step (1 - beta1^0) and the update blows up to NaN.
    at::_foreach_add_(ss, 1);
    at::_fused_adam_(
        ps, gs, ms, vs, max_exp_avg_sqs, ss,
        st->lr, st->beta1, st->beta2, st->weight_decay, st->eps,
        /*amsgrad=*/false, /*maximize=*/false);
}

extern "C" void bridge_fused_adam_zero_grad(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    auto* st = static_cast<BridgeFusedAdam*>(opt.impl);
    // set_to_none semantics (PyTorch default): drop the grad tensor so the next
    // backward allocates a fresh one instead of accumulating onto a zeroed buffer.
    for (auto& p : st->params) {
        p.mutable_grad() = at::Tensor();
    }
}

extern "C" void bridge_free_fused_adam(bridge_optimizer_t opt) {
    if (opt.impl == nullptr) return;
    delete static_cast<BridgeFusedAdam*>(opt.impl);
}

// Losses

extern "C" bridge_tensor_t bridge_mse_loss(bridge_tensor_t input, bridge_tensor_t target) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& y = bridge_to_torch(target);
    return torch_to_bridge(torch::nn::functional::mse_loss(x, y));
}

extern "C" bridge_tensor_t bridge_l1_loss(bridge_tensor_t input, bridge_tensor_t target) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& y = bridge_to_torch(target);
    return torch_to_bridge(torch::nn::functional::l1_loss(x, y));
}

extern "C" bridge_tensor_t bridge_cross_entropy_loss(
    bridge_tensor_t input_logits,
    bridge_tensor_t targets_int64
) {
    const at::Tensor& x = bridge_to_torch(input_logits);
    const at::Tensor& t = bridge_to_torch(targets_int64);
    return torch_to_bridge(torch::nn::functional::cross_entropy(x, t));
}

extern "C" bridge_tensor_t bridge_nll_loss(
    bridge_tensor_t input_log_probs,
    bridge_tensor_t targets_int64
) {
    const at::Tensor& x = bridge_to_torch(input_log_probs);
    const at::Tensor& t = bridge_to_torch(targets_int64);
    return torch_to_bridge(torch::nn::functional::nll_loss(x, t));
}

extern "C" float bridge_item(bridge_tensor_t bt) {
    if (bt.impl == nullptr) return 0.0f;
    return static_cast<at::Tensor*>(bt.impl)
              ->to(torch::kCPU, torch::kFloat32)
              .item<float>();
}

// Tensor initializers + in-place add for residuals.

static std::vector<int64_t> u32_to_i64(const uint32_t* sizes, uint32_t dim) {
    std::vector<int64_t> v(dim);
    for (uint32_t i = 0; i < dim; ++i) v[i] = static_cast<int64_t>(sizes[i]);
    return v;
}

// Initializers allocate on get_current_device(). Each .device(...) on
// TensorOptions routes allocation to the GPU when GPU mode is active, so ops
// that consume these tensors do not hit a device mismatch at runtime.

extern "C" bridge_tensor_t bridge_zeros(const uint32_t* sizes, uint32_t dim, bool_t requires_grad) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(get_current_device()).requires_grad((bool)requires_grad);
    auto t = torch::zeros(u32_to_i64(sizes, dim), opts);
    return torch_to_bridge(std::move(t));
}

extern "C" bridge_tensor_t bridge_ones(const uint32_t* sizes, uint32_t dim, bool_t requires_grad) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(get_current_device()).requires_grad((bool)requires_grad);
    auto t = torch::ones(u32_to_i64(sizes, dim), opts);
    return torch_to_bridge(std::move(t));
}

extern "C" bridge_tensor_t bridge_randn(const uint32_t* sizes, uint32_t dim, bool_t requires_grad) {
    // randn cannot set requires_grad in options before populating, so init then set.
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(get_current_device());
    auto t = torch::randn(u32_to_i64(sizes, dim), opts);
    if (requires_grad) t.set_requires_grad(true);
    return torch_to_bridge(std::move(t));
}

extern "C" bridge_tensor_t bridge_uniform(
    const uint32_t* sizes, uint32_t dim, double lo, double hi, bool_t requires_grad
) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(get_current_device());
    auto t = torch::empty(u32_to_i64(sizes, dim), opts);
    t.uniform_(lo, hi);
    if (requires_grad) t.set_requires_grad(true);
    return torch_to_bridge(std::move(t));
}

extern "C" bridge_tensor_t bridge_kaiming_uniform(
    const uint32_t* sizes, uint32_t dim, int64_t fan_in, bool_t requires_grad
) {
    // Uniform in [-bound, bound] with bound = sqrt(5) * sqrt(3 / fan_in).
    const double gain = std::sqrt(5.0);
    const double bound = gain * std::sqrt(3.0 / static_cast<double>(fan_in));
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(get_current_device());
    auto t = torch::empty(u32_to_i64(sizes, dim), opts);
    t.uniform_(-bound, bound);
    if (requires_grad) t.set_requires_grad(true);
    return torch_to_bridge(std::move(t));
}

extern "C" bridge_tensor_t bridge_from_blob_copy(
    const float32_t* data, const uint32_t* sizes, uint32_t dim, bool_t requires_grad
) {
    auto vec = u32_to_i64(sizes, dim);
    auto view = torch::from_blob(const_cast<float32_t*>(data), vec, torch::kFloat32);
    // .to(device, dtype, non_blocking, copy=true) guarantees libtorch-owned
    // storage even when source and target devices match. For GPU it also issues
    // the host-to-device copy.
    auto t = view.to(get_current_device(), torch::kFloat32, /*non_blocking=*/false, /*copy=*/true);
    if (requires_grad) t.set_requires_grad(true);
    return torch_to_bridge(std::move(t));
}

// Per-tensor device migration. Defined after torch_to_bridge so it can hand
// back a fresh handle to a moved tensor.
extern "C" bridge_tensor_t bridge_tensor_to_device(bridge_tensor_t bt, int32_t device_id) {
    bridge_tensor_t result;
    result.was_freed = false;
    if (bt.impl == nullptr) { result.impl = nullptr; return result; }
    const at::Tensor& src = *static_cast<const at::Tensor*>(bt.impl);
    torch::Device target = parse_device_id(device_id);
    // copy=false: when src is already on target, returns same storage (refcount-
    // shared into a new owned at::Tensor handle). Otherwise allocates on target.
    at::Tensor moved = src.to(target, /*non_blocking=*/false, /*copy=*/false);
    return torch_to_bridge(std::move(moved));
}

extern "C" void bridge_add_inplace(bridge_tensor_t a, bridge_tensor_t b, double alpha) {
    if (a.impl == nullptr || b.impl == nullptr) return;
    at::Tensor& ta = *static_cast<at::Tensor*>(a.impl);
    const at::Tensor& tb = *static_cast<const at::Tensor*>(b.impl);
    ta.add_(tb, alpha);
}

// Ops for CNN / RNN / LM models.
//   - sigmoid / tanh (bridge-level)
//   - avg_pool2d / adaptive_avg_pool2d (ResNet/AlexNet heads)
//   - cat / stack (general composition)
//   - tensor_cast (precision axis)
// All follow the standard pattern: bridge_to_torch -> at:: op -> torch_to_bridge.

// dtype id encoding for the C ABI (shared with the precision axis):
//   0 = float32, 1 = float16(half), 2 = bfloat16, 3 = float8_e4m3fn
static torch::ScalarType parse_dtype_id(int32_t id) {
    switch (id) {
        case 1: return torch::kHalf;
        case 2: return torch::kBFloat16;
        case 3: return torch::kFloat8_e4m3fn;
        default: return torch::kFloat32;
    }
}

extern "C" bridge_tensor_t bridge_sigmoid(bridge_tensor_t input) {
    return torch_to_bridge(torch::sigmoid(bridge_to_torch(input)));
}

extern "C" bridge_tensor_t bridge_tanh(bridge_tensor_t input) {
    return torch_to_bridge(torch::tanh(bridge_to_torch(input)));
}

extern "C" bridge_tensor_t bridge_avg_pool2d(
    bridge_tensor_t input,
    int kernel_size,
    int stride,
    int padding,
    bool ceil_mode,
    bool count_include_pad
) {
    auto x = bridge_to_torch(input);
    auto out = at::avg_pool2d(
        x,
        /*kernel_size=*/{kernel_size, kernel_size},
        /*stride=*/{stride, stride},
        /*padding=*/{padding, padding},
        ceil_mode,
        count_include_pad);
    return torch_to_bridge(std::move(out));
}

extern "C" bridge_tensor_t bridge_adaptive_avg_pool2d(
    bridge_tensor_t input,
    int out_h,
    int out_w
) {
    auto out = at::adaptive_avg_pool2d(bridge_to_torch(input), {out_h, out_w});
    return torch_to_bridge(std::move(out));
}

extern "C" bridge_tensor_t bridge_cat(
    const bridge_tensor_t* tensors,
    uint32_t n,
    int64_t dim
) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
        if (tensors[i].impl != nullptr) v.push_back(bridge_to_torch(tensors[i]));
    return torch_to_bridge(at::cat(v, dim));
}

extern "C" bridge_tensor_t bridge_stack(
    const bridge_tensor_t* tensors,
    uint32_t n,
    int64_t dim
) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
        if (tensors[i].impl != nullptr) v.push_back(bridge_to_torch(tensors[i]));
    return torch_to_bridge(at::stack(v, dim));
}

extern "C" bridge_tensor_t bridge_tensor_cast(bridge_tensor_t bt, int32_t dtype_id) {
    if (bt.impl == nullptr) { bridge_tensor_t out{nullptr, false}; return out; }
    return torch_to_bridge(bridge_to_torch(bt).to(parse_dtype_id(dtype_id)));
}

// Batch normalization (training + eval).
// running_mean / running_var are non-grad buffers. When training=true,
// at::batch_norm updates them in place through the shared storage, so the
// Chapel-side BridgeTensors that own that storage see the running stats
// advance across calls (matching nn.BatchNorm2d semantics). weight/bias may
// be NULL (affine=false); running_mean/var may be NULL (use batch stats only).

// Numerics control for the fusion end-to-end test: route the unfused BN through
// ATen's native CUDA kernel instead of cuDNN (same math, different rounding).
static bool g_bn_cudnn = true;
extern "C" void bridge_set_bn_cudnn(bool_t enabled) { g_bn_cudnn = enabled != 0; }

extern "C" bridge_tensor_t bridge_batch_norm(
    bridge_tensor_t input,
    bridge_tensor_t weight,
    bridge_tensor_t bias,
    bridge_tensor_t running_mean,
    bridge_tensor_t running_var,
    bool training,
    double momentum,
    double eps
) {
    const at::Tensor& x = bridge_to_torch(input);
    c10::optional<at::Tensor> w_opt, b_opt, rm_opt, rv_opt;
    if (weight.impl != nullptr)        w_opt  = bridge_to_torch(weight);
    if (bias.impl != nullptr)          b_opt  = bridge_to_torch(bias);
    if (running_mean.impl != nullptr)  rm_opt = bridge_to_torch(running_mean);
    if (running_var.impl != nullptr)   rv_opt = bridge_to_torch(running_var);
    auto out = at::batch_norm(
        x, w_opt, b_opt, rm_opt, rv_opt,
        training, momentum, eps, /*cudnn_enabled=*/g_bn_cudnn);
    return torch_to_bridge(std::move(out));
}

// Conv-net operator fusion and channels_last.
// Fused BN(train)+ReLU, BN+add+ReLU and bias+ReLU (forward and backward) as
// libtorch autograd Functions over the nvcc-built kernels in fused_ops.cu.
// Cases the kernels do not cover (CPU, eval-mode BN, non-fp32, non-4D) take the
// unfused ATen composite, so callers can use these entry points everywhere.

#if defined(BRIDGE_HAS_CUDA) && defined(CHAI_HAS_FUSED_CUDA)
#  include <chai_fused_ops.h>
#  define CHAI_FUSED_CUDA 1
#endif

static bool g_fused_ops_enabled = true;  // runtime A/B switch (parity tests)

extern "C" void bridge_set_fused_ops_enabled(bool_t enabled) { g_fused_ops_enabled = enabled != 0; }
extern "C" bool_t bridge_fused_ops_available(void) {
#ifdef CHAI_FUSED_CUDA
    return 1;
#else
    return 0;
#endif
}

// Profiler range control for nsys --capture-range=cudaProfilerApi.
extern "C" void bridge_cuda_profiler_start(void) {
#ifdef CHAI_FUSED_CUDA
    chai_cuda_profiler_start();
#endif
}
extern "C" void bridge_cuda_profiler_stop(void) {
#ifdef CHAI_FUSED_CUDA
    chai_cuda_profiler_stop();
#endif
}

namespace {

at::Tensor opt_handle(const bridge_tensor_t& bt) {
    return bt.impl != nullptr ? bridge_to_torch(bt) : at::Tensor();
}

// [C] per-channel vector the kernels can read/write directly (or absent).
bool chan_vec_ok(const at::Tensor& t, const at::Tensor& x) {
    return !t.defined() || (t.device() == x.device() && t.scalar_type() == at::kFloat &&
                            t.is_contiguous() && t.numel() == x.size(1));
}

bool fusable(const at::Tensor& x) {
#ifdef CHAI_FUSED_CUDA
    return g_fused_ops_enabled && x.is_cuda() && x.scalar_type() == at::kFloat &&
           x.dim() == 4 && x.numel() > 0 && x.numel() < (int64_t(1) << 31);
#else
    (void)x;
    return false;
#endif
}

#ifdef CHAI_FUSED_CUDA
using torch::autograd::AutogradContext;
using torch::autograd::tensor_list;

chai_geom_t make_geom(const at::Tensor& x, bool cl) {
    chai_geom_t g;
    g.N = x.size(0); g.C = x.size(1); g.HW = x.size(2) * x.size(3); g.cl = cl;
    g.num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    return g;
}
float* fp(const at::Tensor& t) { return t.defined() ? t.data_ptr<float>() : nullptr; }
// Possibly-absent tensors cross Function::apply as optionals: an undefined
// at::Tensor argument makes autograd's VariableInfo throw ("tensor does not
// have a device"); a nullopt is recorded as a non-variable input.
using OptT = c10::optional<at::Tensor>;
OptT opt(const at::Tensor& t) { return t.defined() ? OptT(t) : OptT(); }
at::Tensor val(const OptT& t) { return t.has_value() ? *t : at::Tensor(); }
void* cur_stream() { return static_cast<void*>(at::cuda::getCurrentCUDAStream().stream()); }
at::Tensor ws_for(const chai_geom_t& g, const at::Tensor& x) {
    return at::empty({chai_fused_workspace_floats(g)}, x.options());
}

// Side gradients. A residual block's input y = relu(bn(...)) has two consumers,
// the block's first convolution and the skip path, so autograd would sum two
// gradients for y with a separate add kernel. Instead the first convolution
// (ConvSideFn) claims y's slot and hands its input gradient to the producer
// (FusedBnReluFn), whose backward reduction reads gy + gy2 in the same pass.
// Autograd guarantees the order: the convolution consumes y, so its backward
// finishes before y's producer is scheduled. When a slot is missing (unfused
// producer, second backward through a retained graph), the gradient is
// returned the normal way.
struct SideSlot {
    c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl> owner;  // pins the address
    int64_t id;
    bool claimed = false;
    at::Tensor g;
    SideSlot(const at::Tensor& y, int64_t i) : owner(y.getIntrusivePtr()), id(i) {}
};
std::mutex g_side_mu;
std::unordered_map<int64_t, SideSlot> g_side;  // key: producer output's TensorImpl*
int64_t g_side_next = 1;

// in == false: slot for a fused op's output, claimed by a consumer that hands the
// producer a gradient (ConvSideFn). in == true: slot for a fused BN's input x,
// claimed by another consumer of x that hands its gradient of x to that BN,
// which adds it into dx (DenseCatFn). TensorImpl pointers are 8-byte aligned,
// so the low bit separates the two kinds of key.
int64_t side_key(const at::Tensor& t, bool in = false) {
    return reinterpret_cast<int64_t>(t.unsafeGetTensorImpl()) | (in ? 1 : 0);
}

int64_t side_register(const at::Tensor& y, bool in = false) {
    std::lock_guard<std::mutex> lk(g_side_mu);
    if (g_side.size() > 1024)  // forward passes that never ran backward
        for (auto it = g_side.begin(); it != g_side.end();)
            it = it->second.owner.expired() ? g_side.erase(it) : std::next(it);
    const int64_t id = g_side_next++;
    g_side.insert_or_assign(side_key(y, in), SideSlot(y, id));
    return id;
}
// Claim x's slot for one consumer; returns its id, or 0 if x has none.
int64_t side_claim(const at::Tensor& x, bool in = false) {
    std::lock_guard<std::mutex> lk(g_side_mu);
    auto it = g_side.find(side_key(x, in));
    if (it == g_side.end() || it->second.claimed || it->second.owner.expired()) return 0;
    it->second.claimed = true;
    return it->second.id;
}
bool side_put(int64_t key, int64_t id, const at::Tensor& g) {
    std::lock_guard<std::mutex> lk(g_side_mu);
    auto it = g_side.find(key);
    if (it == g_side.end() || it->second.id != id) return false;
    it->second.g = g;
    return true;
}
at::Tensor side_take(int64_t key, int64_t id) {
    std::lock_guard<std::mutex> lk(g_side_mu);
    auto it = g_side.find(key);
    if (it == g_side.end() || it->second.id != id) return at::Tensor();
    auto g = std::move(it->second.g);
    g_side.erase(it);
    return g;
}

struct FusedBnReluFn : public torch::autograd::Function<FusedBnReluFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in, OptT res_in,
                              OptT gamma_in, OptT beta_in, OptT rmean_in,
                              OptT rvar_in, double momentum, double eps, bool side, bool side_in) {
        const auto fmt = x_in.suggest_memory_format();
        const bool cl = fmt == at::MemoryFormat::ChannelsLast;
        auto x = x_in.contiguous(fmt);
        auto res = res_in.has_value() ? res_in->contiguous(fmt) : at::Tensor();
        auto gamma = val(gamma_in), beta = val(beta_in), rmean = val(rmean_in), rvar = val(rvar_in);
        const auto g = make_geom(x, cl);
        auto y = at::empty(x.sizes(), x.options().memory_format(fmt));
        auto mean = at::empty({g.C}, x.options()), invstd = at::empty({g.C}, x.options());
        auto ws = ws_for(g, x);
        const int err = chai_bn_relu_fwd(fp(x), fp(res), fp(gamma), fp(beta), fp(rmean), fp(rvar),
                                         (float)momentum, (float)eps, g, fp(ws), fp(mean), fp(invstd),
                                         fp(y), cur_stream());
        TORCH_CHECK(err == 0, "chai_bn_relu_fwd: CUDA error ", err);
        ctx->save_for_backward({x, y, gamma, mean, invstd});
        ctx->saved_data["cl"] = cl;
        ctx->saved_data["has_res"] = res.defined();
        ctx->saved_data["side_key"] = side ? side_key(y) : int64_t(0);
        ctx->saved_data["side_id"] = side ? side_register(y) : int64_t(0);
        ctx->saved_data["side_in_key"] = side_in ? side_key(x_in, true) : int64_t(0);
        ctx->saved_data["side_in_id"] = side_in ? side_register(x_in, true) : int64_t(0);
        return y;
    }

    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto s = ctx->get_saved_variables();
        const at::Tensor &x = s[0], &y = s[1], &gamma = s[2], &mean = s[3], &invstd = s[4];
        const bool cl = ctx->saved_data["cl"].toBool();
        const bool has_res = ctx->saved_data["has_res"].toBool();
        const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
        auto gy = grads[0].contiguous(fmt);
        const int64_t sid = ctx->saved_data["side_id"].toInt();
        auto gy2 = sid ? side_take(ctx->saved_data["side_key"].toInt(), sid) : at::Tensor();
        if (gy2.defined()) gy2 = gy2.contiguous(fmt);
        const auto g = make_geom(x, cl);
        auto dx = at::empty(x.sizes(), x.options().memory_format(fmt));
        // gy + gy2 is masked and stored once (as the residual grad, or scratch)
        auto gres = (has_res || gy2.defined()) ? at::empty(x.sizes(), x.options().memory_format(fmt))
                                               : at::Tensor();
        at::Tensor dgamma, dbeta;
        if (gamma.defined()) { dgamma = at::empty({g.C}, x.options()); dbeta = at::empty({g.C}, x.options()); }
        auto ws = ws_for(g, x);
        // Another consumer's gradient of x (DenseCatFn), read in place as an NHWC
        // channel window (row stride = the concatenation's channel count).
        const int64_t sin = ctx->saved_data["side_in_id"].toInt();
        auto gadd = sin ? side_take(ctx->saved_data["side_in_key"].toInt(), sin) : at::Tensor();
        chai_ld_t ld;
        bool add_late = false;
        if (gadd.defined()) {
            if (!cl) add_late = true;
            else {
                const int64_t a = gadd.stride(3), H = gadd.size(2), W = gadd.size(3);
                const bool win = gadd.stride(1) == 1 && a >= g.C && gadd.stride(2) == W * a &&
                                 gadd.stride(0) == H * W * a;
                if (!win) gadd = gadd.contiguous(fmt); else ld.a = a;
            }
        }
        const int err = chai_bn_relu_bwd(fp(gy), fp(y), fp(x), fp(gamma), fp(mean), fp(invstd), g,
                                         fp(ws), fp(gres), fp(dx), fp(dgamma), fp(dbeta), cur_stream(),
                                         ld, fp(gy2), add_late ? nullptr : fp(gadd));
        TORCH_CHECK(err == 0, "chai_bn_relu_bwd: CUDA error ", err);
        if (add_late) dx.add_(gadd);
        // one slot per forward argument (x, res, gamma, beta, rm, rv, momentum, eps, side, side_in)
        return {dx, has_res ? gres : at::Tensor(), dgamma, dbeta, at::Tensor(), at::Tensor(),
                at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }
};

// cat([x, c], dim 1) for a DenseNet layer whose input x also feeds a fused
// BN (+ReLU). The x-part of the gradient is handed to that BN (it adds it into
// dx in its apply pass) instead of being summed with the BN's dx by autograd's
// add kernel. Ordering: the BN's output leads (via the layer's convolutions)
// to c, so the BN's backward runs after this one.
struct DenseCatFn : public torch::autograd::Function<DenseCatFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x, at::Tensor c) {
        const int64_t id = side_claim(x, true);
        ctx->saved_data["key"] = id ? side_key(x, true) : int64_t(0);
        ctx->saved_data["id"] = id;
        ctx->saved_data["cx"] = x.size(1);
        ctx->saved_data["cc"] = c.size(1);
        return at::cat({x, c}, 1);
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        const at::Tensor& g = grads[0];
        const int64_t cx = ctx->saved_data["cx"].toInt(), cc = ctx->saved_data["cc"].toInt();
        auto gx = g.narrow(1, 0, cx), gc = g.narrow(1, cx, cc);
        const int64_t id = ctx->saved_data["id"].toInt();
        if (id && side_put(ctx->saved_data["key"].toInt(), id, gx)) gx = at::Tensor();
        return {gx, gc};
    }
};

// 2x2 / stride-2 average pool on NHWC tensors with even H, W (DenseNet
// transitions). ATen's NHWC avg_pool2d backward is slow for this case.
struct AvgPool2Fn : public torch::autograd::Function<AvgPool2Fn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in) {
        auto x = x_in.contiguous(at::MemoryFormat::ChannelsLast);
        const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
        auto y = at::empty({N, C, H / 2, W / 2}, x.options().memory_format(at::MemoryFormat::ChannelsLast));
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int err = chai_avgpool2_fwd(fp(x), N, H, W, C, fp(y), sms, cur_stream());
        TORCH_CHECK(err == 0, "chai_avgpool2_fwd: CUDA error ", err);
        ctx->saved_data["H"] = H;
        ctx->saved_data["W"] = W;
        return y;
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto gy = grads[0].contiguous(at::MemoryFormat::ChannelsLast);
        if ((reinterpret_cast<uintptr_t>(gy.data_ptr()) & 15u) != 0) gy = gy.clone(at::MemoryFormat::ChannelsLast);
        const int64_t N = gy.size(0), C = gy.size(1), H = ctx->saved_data["H"].toInt(), W = ctx->saved_data["W"].toInt();
        auto dx = at::empty({N, C, H, W}, gy.options().memory_format(at::MemoryFormat::ChannelsLast));
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int err = chai_avgpool2_bwd(fp(gy), N, H, W, C, fp(dx), sms, cur_stream());
        TORCH_CHECK(err == 0, "chai_avgpool2_bwd: CUDA error ", err);
        return {dx};
    }
};

struct FusedBiasReluFn : public torch::autograd::Function<FusedBiasReluFn> {
    // force_cl: treat x as NHWC regardless of its strides (an [M, F, 1, 1] view of
    // a row-major GEMM output, which ATen classifies as NCHW).
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in, at::Tensor bias, bool force_cl) {
        const bool cl = force_cl || x_in.suggest_memory_format() == at::MemoryFormat::ChannelsLast;
        const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
        auto x = x_in.contiguous(fmt);
        const auto g = make_geom(x, cl);
        auto y = at::empty(x.sizes(), x.options().memory_format(fmt));
        const int err = chai_bias_relu_fwd(fp(x), fp(bias), g, fp(y), cur_stream());
        TORCH_CHECK(err == 0, "chai_bias_relu_fwd: CUDA error ", err);
        ctx->save_for_backward({y});
        ctx->saved_data["cl"] = cl;
        return y;
    }

    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto y = ctx->get_saved_variables()[0];
        const bool cl = ctx->saved_data["cl"].toBool();
        const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
        auto gy = grads[0].contiguous(fmt);
        const auto g = make_geom(y, cl);
        auto dx = at::empty(y.sizes(), y.options().memory_format(fmt));
        auto dbias = at::empty({g.C}, y.options());
        auto ws = ws_for(g, y);
        const int err = chai_bias_relu_bwd(fp(gy), fp(y), g, fp(ws), fp(dx), fp(dbias), cur_stream());
        TORCH_CHECK(err == 0, "chai_bias_relu_bwd: CUDA error ", err);
        return {dx, dbias, at::Tensor()};
    }
};
// Pre-LN transformer residual add + LayerNorm: (s, y) = (x + d [+ bias], LN(s)).
// s is the residual stream (next block's skip input), y feeds the next sublayer.
// Backward returns one tensor gx for x, d and (row-summed) bias: autograd's
// gradient-accumulation add for the residual stream, the bias-gradient sum of
// the producing (bias-free) GEMM and LayerNorm's separate gamma/beta kernel
// all happen inside the LayerNorm backward pass.
at::Tensor c16(const at::Tensor& t) {
    auto c = t.contiguous();
    return (reinterpret_cast<uintptr_t>(c.data_ptr()) & 15u) == 0 ? c : c.clone();
}
struct AddLnFn : public torch::autograd::Function<AddLnFn> {
    static tensor_list forward(AutogradContext* ctx, at::Tensor x, at::Tensor d, OptT bias,
                               OptT gamma, OptT beta, double eps) {
        const int64_t D = x.size(-1), R = x.numel() / D;
        auto s = at::empty_like(x, at::MemoryFormat::Contiguous), y = at::empty_like(s);
        auto mean = at::empty({R}, x.options()), rstd = at::empty({R}, x.options());
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const int err = chai_add_ln_fwd(fp(x), fp(d), fp(val(bias)), fp(val(gamma)), fp(val(beta)), R, D,
                                        (float)eps, fp(s), fp(y), fp(mean), fp(rstd), sms, cur_stream());
        TORCH_CHECK(err == 0, "chai_add_ln_fwd: CUDA error ", err);
        ctx->save_for_backward({s, val(gamma), mean, rstd});
        ctx->saved_data["bias"] = bias.has_value();
        ctx->saved_data["beta"] = beta.has_value();
        return {s, y};
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto sv = ctx->get_saved_variables();
        const at::Tensor &s = sv[0], &gamma = sv[1], &mean = sv[2], &rstd = sv[3];
        const int64_t D = s.size(-1), R = s.numel() / D;
        const at::Tensor gs = grads[0].defined() ? c16(grads[0]) : at::Tensor();
        const at::Tensor gy = grads[1].defined() ? c16(grads[1]) : at::zeros_like(s);
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        auto gx = at::empty_like(s);
        auto part = at::empty({3 * D * chai_add_ln_bwd_blocks(R, sms)}, s.options());
        const auto vo = s.options();
        at::Tensor dg = gamma.defined() ? at::empty({D}, vo) : at::Tensor();
        at::Tensor db = ctx->saved_data["beta"].toBool() ? at::empty({D}, vo) : at::Tensor();
        at::Tensor dbias = ctx->saved_data["bias"].toBool() ? at::empty({D}, vo) : at::Tensor();
        const int err = chai_add_ln_bwd(fp(gy), fp(gs), fp(s), fp(gamma), fp(mean), fp(rstd), R, D,
                                        fp(gx), fp(part), fp(dg), fp(db), fp(dbias), sms, cur_stream());
        TORCH_CHECK(err == 0, "chai_add_ln_bwd: CUDA error ", err);
        if (dg.defined()) dg = dg.view(gamma.sizes());
        return {gx, gx, dbias, dg, db, at::Tensor()};
    }
};
// Self-attention q, k, v projections of one input x. Forward: three GEMMs with
// the bias in the GEMM epilogue (addmm; ATen's linear on a 3-D input runs a
// GEMM and then a separate broadcast-add kernel). Backward: the input gradient
// dq Wq + dk Wk + dv Wv is accumulated by the GEMMs (beta = 1) instead of two
// autograd add kernels, and the three bias gradients come from one kernel.
struct QkvFn : public torch::autograd::Function<QkvFn> {
    static tensor_list forward(AutogradContext* ctx, at::Tensor x, at::Tensor wq, at::Tensor wk,
                               at::Tensor wv, at::Tensor bq, at::Tensor bk, at::Tensor bv) {
        auto x2 = x.reshape({-1, x.size(-1)});
        auto osz = x.sizes().vec();
        osz.back() = wq.size(0);
        auto q = at::addmm(bq, x2, wq.t()), k = at::addmm(bk, x2, wk.t()), v = at::addmm(bv, x2, wv.t());
        ctx->save_for_backward({x2, wq, wk, wv});
        ctx->saved_data["xsz"] = x.sizes().vec();
        return {q.view(osz), k.view(osz), v.view(osz)};
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto sv = ctx->get_saved_variables();
        const at::Tensor &x2 = sv[0], &wq = sv[1], &wk = sv[2], &wv = sv[3];
        const int64_t M = x2.size(0), N = wq.size(0);
        at::Tensor g[3];
        for (int i = 0; i < 3; ++i)
            g[i] = grads[i].defined() ? c16(grads[i].reshape({M, N})) : at::zeros({M, N}, x2.options());
        auto dx = at::mm(g[0], wq);
        dx.addmm_(g[1], wk);
        dx.addmm_(g[2], wv);
        auto dwq = at::mm(g[0].t(), x2), dwk = at::mm(g[1].t(), x2), dwv = at::mm(g[2].t(), x2);
        const auto vo = x2.options();
        auto dbq = at::empty({N}, vo), dbk = at::empty({N}, vo), dbv = at::empty({N}, vo);
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        auto part = at::empty({3 * N * chai_colsum3_partials(M, N, sms)}, vo);
        const int err = chai_colsum3(fp(g[0]), fp(g[1]), fp(g[2]), M, N, fp(part), fp(dbq), fp(dbk), fp(dbv),
                                     sms, cur_stream());
        TORCH_CHECK(err == 0, "chai_colsum3: CUDA error ", err);
        return {dx.view(ctx->saved_data["xsz"].toIntVector()), dwq, dwk, dwv, dbq, dbk, dbv};
    }
};

// Downsample residual-block tail y = relu(bn(x) + bn_r(xr)): the skip branch's
// BN is applied inside the same elementwise pass, so its output is never stored.
struct FusedBn2AddReluFn : public torch::autograd::Function<FusedBn2AddReluFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in, at::Tensor xr_in,
                              OptT gamma_in, OptT beta_in, OptT rm_in, OptT rv_in,
                              OptT gr_in, OptT br_in, OptT rmr_in, OptT rvr_in,
                              double momentum, double eps, bool side) {
        const auto fmt = x_in.suggest_memory_format();
        const bool cl = fmt == at::MemoryFormat::ChannelsLast;
        auto x = x_in.contiguous(fmt), xr = xr_in.contiguous(fmt);
        auto gamma = val(gamma_in), beta = val(beta_in), gr = val(gr_in), br = val(br_in);
        const auto g = make_geom(x, cl);
        const auto o = x.options();
        auto y = at::empty(x.sizes(), o.memory_format(fmt));
        auto mean = at::empty({g.C}, o), invstd = at::empty({g.C}, o);
        auto mean_r = at::empty({g.C}, o), invstd_r = at::empty({g.C}, o);
        auto ws = ws_for(g, x), ws_r = ws_for(g, x);
        const int err = chai_bn2_add_relu_fwd(fp(x), fp(gamma), fp(beta), fp(val(rm_in)), fp(val(rv_in)),
                                              fp(xr), fp(gr), fp(br), fp(val(rmr_in)), fp(val(rvr_in)),
                                              (float)momentum, (float)eps, g, fp(ws), fp(ws_r), fp(mean),
                                              fp(invstd), fp(mean_r), fp(invstd_r), fp(y), cur_stream());
        TORCH_CHECK(err == 0, "chai_bn2_add_relu_fwd: CUDA error ", err);
        ctx->save_for_backward({x, xr, y, gamma, mean, invstd, gr, mean_r, invstd_r});
        ctx->saved_data["cl"] = cl;
        ctx->saved_data["side_key"] = side ? side_key(y) : int64_t(0);
        ctx->saved_data["side_id"] = side ? side_register(y) : int64_t(0);
        return y;
    }

    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto s = ctx->get_saved_variables();
        const at::Tensor &x = s[0], &xr = s[1], &y = s[2], &gamma = s[3], &mean = s[4], &invstd = s[5],
                         &gr = s[6], &mean_r = s[7], &invstd_r = s[8];
        const bool cl = ctx->saved_data["cl"].toBool();
        const auto fmt = cl ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
        auto gy = grads[0].contiguous(fmt);
        const int64_t sid = ctx->saved_data["side_id"].toInt();
        auto gy2 = sid ? side_take(ctx->saved_data["side_key"].toInt(), sid) : at::Tensor();
        if (gy2.defined()) gy2 = gy2.contiguous(fmt);
        const auto g = make_geom(x, cl);
        const auto o = x.options();
        auto gp = at::empty(x.sizes(), o.memory_format(fmt));   // g' = (gy [+ gy2]) * [y > 0]
        auto dx = at::empty(x.sizes(), o.memory_format(fmt)), dxr = at::empty(x.sizes(), o.memory_format(fmt));
        at::Tensor dgamma, dbeta, dgr, dbr;
        if (gamma.defined()) { dgamma = at::empty({g.C}, o); dbeta = at::empty({g.C}, o); }
        if (gr.defined())    { dgr = at::empty({g.C}, o);    dbr = at::empty({g.C}, o); }
        auto ws = ws_for(g, x);
        int err = chai_bn_relu_bwd(fp(gy), fp(y), fp(x), fp(gamma), fp(mean), fp(invstd), g, fp(ws),
                                   fp(gp), fp(dx), fp(dgamma), fp(dbeta), cur_stream(), chai_ld_t(), fp(gy2));
        TORCH_CHECK(err == 0, "chai_bn_relu_bwd (bn2, main): CUDA error ", err);
        // g' is already masked; the second pass re-applies the (idempotent) mask
        err = chai_bn_relu_bwd(fp(gp), fp(y), fp(xr), fp(gr), fp(mean_r), fp(invstd_r), g, fp(ws),
                               nullptr, fp(dxr), fp(dgr), fp(dbr), cur_stream());
        TORCH_CHECK(err == 0, "chai_bn_relu_bwd (bn2, skip): CUDA error ", err);
        const at::Tensor U;
        // x, xr, gamma, beta, rm, rv, gamma_r, beta_r, rm_r, rv_r, momentum, eps, side
        return {dx, dxr, dgamma, dbeta, U, U, dgr, dbr, U, U, U, U, U};
    }
};

// Bias-free convolution that delivers its input gradient to the side slot of
// x's producer (see SideSlot) instead of returning it to autograd.
struct ConvSideFn : public torch::autograd::Function<ConvSideFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x, at::Tensor w, int64_t stride,
                              int64_t pad, int64_t key, int64_t id) {
        ctx->save_for_backward({x, w});
        ctx->saved_data["stride"] = stride; ctx->saved_data["pad"] = pad;
        ctx->saved_data["key"] = key; ctx->saved_data["id"] = id;
        return at::convolution(x, w, c10::nullopt, {stride, stride}, {pad, pad}, {1, 1}, false, {0, 0}, 1);
    }

    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto sv = ctx->get_saved_variables();
        const int64_t st = ctx->saved_data["stride"].toInt(), pd = ctx->saved_data["pad"].toInt();
        auto r = at::convolution_backward(grads[0], sv[0], sv[1], c10::nullopt, {st, st}, {pd, pd},
                                          {1, 1}, false, {0, 0}, 1,
                                          {ctx->needs_input_grad(0), ctx->needs_input_grad(1), false});
        auto dx = std::get<0>(r);
        if (dx.defined() && side_put(ctx->saved_data["key"].toInt(), ctx->saved_data["id"].toInt(), dx))
            dx = at::Tensor();  // the producer adds it inside its own backward reduction
        return {dx, std::get<1>(r), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
    }
};
#endif  // CHAI_FUSED_CUDA

}  // namespace

// y = relu(batch_norm(x) [+ residual]). residual may be NULL.
extern "C" bridge_tensor_t bridge_fused_bn_relu(
    bridge_tensor_t input, bridge_tensor_t residual,
    bridge_tensor_t weight, bridge_tensor_t bias,
    bridge_tensor_t running_mean, bridge_tensor_t running_var,
    bool training, double momentum, double eps
) {
    const at::Tensor& x = bridge_to_torch(input);
    auto res = opt_handle(residual), w = opt_handle(weight), b = opt_handle(bias);
    auto rm = opt_handle(running_mean), rv = opt_handle(running_var);
#ifdef CHAI_FUSED_CUDA
    if (training && fusable(x) && chan_vec_ok(w, x) && chan_vec_ok(b, x) &&
        chan_vec_ok(rm, x) && chan_vec_ok(rv, x) &&
        (!res.defined() || (res.sizes() == x.sizes() && res.device() == x.device() &&
                            res.scalar_type() == at::kFloat)))
    {
        // Offer y's side slot only when y will be part of a backward graph,
        // and x's (input) slot only when x needs a gradient.
        const bool side = at::GradMode::is_enabled() &&
                          (x.requires_grad() || (w.defined() && w.requires_grad()));
        const bool side_in = at::GradMode::is_enabled() && x.requires_grad();
        return torch_to_bridge(FusedBnReluFn::apply(x, opt(res), opt(w), opt(b), opt(rm), opt(rv),
                                                    momentum, eps, side, side_in));
    }
#endif
    auto z = at::batch_norm(x, w, b, rm, rv, training, momentum, eps, /*cudnn_enabled=*/g_bn_cudnn);
    if (res.defined()) z = z + res;
    return torch_to_bridge(at::relu(z));
}

// y = relu(batch_norm(x) + batch_norm_r(xr)): the tail of a ResNet downsample
// block, where the skip branch is conv -> BN. Training mode only when fused.
extern "C" bridge_tensor_t bridge_fused_bn2_add_relu(
    bridge_tensor_t input, bridge_tensor_t weight, bridge_tensor_t bias,
    bridge_tensor_t running_mean, bridge_tensor_t running_var,
    bridge_tensor_t input_r, bridge_tensor_t weight_r, bridge_tensor_t bias_r,
    bridge_tensor_t running_mean_r, bridge_tensor_t running_var_r,
    bool training, double momentum, double eps
) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& xr = bridge_to_torch(input_r);
    auto w = opt_handle(weight), b = opt_handle(bias), rm = opt_handle(running_mean), rv = opt_handle(running_var);
    auto wr = opt_handle(weight_r), br = opt_handle(bias_r);
    auto rmr = opt_handle(running_mean_r), rvr = opt_handle(running_var_r);
#ifdef CHAI_FUSED_CUDA
    if (training && fusable(x) && xr.sizes() == x.sizes() && xr.device() == x.device() &&
        xr.scalar_type() == at::kFloat && xr.suggest_memory_format() == x.suggest_memory_format() &&
        chan_vec_ok(w, x) && chan_vec_ok(b, x) && chan_vec_ok(rm, x) && chan_vec_ok(rv, x) &&
        chan_vec_ok(wr, x) && chan_vec_ok(br, x) && chan_vec_ok(rmr, x) && chan_vec_ok(rvr, x)) {
        const bool side = at::GradMode::is_enabled() &&
                          (x.requires_grad() || xr.requires_grad() || (w.defined() && w.requires_grad()));
        return torch_to_bridge(FusedBn2AddReluFn::apply(x, xr, opt(w), opt(b), opt(rm), opt(rv), opt(wr),
                                                        opt(br), opt(rmr), opt(rvr), momentum, eps, side));
    }
#endif
    auto r = at::batch_norm(xr, wr, br, rmr, rvr, training, momentum, eps, /*cudnn_enabled=*/g_bn_cudnn);
    auto z = at::batch_norm(x, w, b, rm, rv, training, momentum, eps, /*cudnn_enabled=*/g_bn_cudnn);
    return torch_to_bridge(at::relu(z + r));
}

// Bias-free conv2d for the first convolution of a residual block. If x is the
// output of a fused BN+ReLU in the same backward graph, the convolution's input
// gradient is summed inside that op's backward (no separate add kernel).
extern "C" bridge_tensor_t bridge_conv2d_side(bridge_tensor_t input, bridge_tensor_t kernel,
                                              int stride, int padding) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& w = bridge_to_torch(kernel);
#ifdef CHAI_FUSED_CUDA
    if (fusable(x) && at::GradMode::is_enabled()) {
        if (const int64_t id = side_claim(x))
            return torch_to_bridge(ConvSideFn::apply(x, w, stride, padding, side_key(x), id));
    }
#endif
    return torch_to_bridge(torch::conv2d(x, w, at::Tensor(), stride, padding));
}

// y = relu(x + bias.view(1,C,1,1)): the epilogue of a bias-free conv2d call.
extern "C" bridge_tensor_t bridge_fused_bias_relu(bridge_tensor_t input, bridge_tensor_t bias) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& b = bridge_to_torch(bias);
#ifdef CHAI_FUSED_CUDA
    if (fusable(x) && chan_vec_ok(b, x))
        return torch_to_bridge(FusedBiasReluFn::apply(x, b, false));
#endif
    return torch_to_bridge(at::relu(x + b.view({1, -1, 1, 1})));
}

// Max-pool, linear+ReLU and a fused Inception block.
// Each entry point checks eligibility and otherwise runs the unfused ATen
// ops with identical math (the reference path for parity tests).

namespace {
#ifdef CHAI_FUSED_CUDA
const auto kCL = at::MemoryFormat::ChannelsLast;
at::Tensor cl_empty(at::IntArrayRef sizes, const at::TensorOptions& o) {
    return at::empty(sizes, o.memory_format(kCL));
}
int num_sms() { return at::cuda::getCurrentDeviceProperties()->multiProcessorCount; }

chai_pool_t make_pool(int64_t N, int64_t C, int64_t H, int64_t W, int64_t k, int64_t s, int64_t p) {
    chai_pool_t P;
    P.N = N; P.C = C; P.H = H; P.W = W;
    P.OH = (H + 2 * p - k) / s + 1; P.OW = (W + 2 * p - k) / s + 1;
    P.k = (int)k; P.s = (int)s; P.p = (int)p; P.num_sms = num_sms();
    return P;
}

// (y, offsets) = maxpool(x) or relu(maxpool(x + bias)); x NHWC contiguous.
std::pair<at::Tensor, at::Tensor> pool_fwd(const at::Tensor& x, const at::Tensor& bias,
                                           int64_t k, int64_t s, int64_t p) {
    const auto P = make_pool(x.size(0), x.size(1), x.size(2), x.size(3), k, s, p);
    auto y = cl_empty({P.N, P.C, P.OH, P.OW}, x.options());
    auto off = cl_empty({P.N, P.C, P.OH, P.OW}, x.options().dtype(at::kByte));
    const int err = chai_maxpool_fwd(fp(x), bias.defined() ? fp(bias) : nullptr, P, fp(y),
                                     off.data_ptr<uint8_t>(), cur_stream());
    TORCH_CHECK(err == 0, "chai_maxpool_fwd: CUDA error ", err);
    return {y, off};
}

bool pool_ok(const at::Tensor& x, int64_t k, int64_t s, int64_t p) {
    return fusable(x) && x.suggest_memory_format() == kCL && k * k <= 256 && s >= 1 &&
           p >= 0 && 2 * p <= k && x.size(2) + 2 * p >= k && x.size(3) + 2 * p >= k;
}

struct MaxPoolFn : public torch::autograd::Function<MaxPoolFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in, int64_t k, int64_t s, int64_t p) {
        auto x = x_in.contiguous(kCL);
        auto [y, off] = pool_fwd(x, at::Tensor(), k, s, p);
        ctx->saved_data["off"] = off;
        ctx->saved_data["geom"] = std::vector<int64_t>{x.size(0), x.size(1), x.size(2), x.size(3), k, s, p};
        return y;
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto off = ctx->saved_data["off"].toTensor();
        auto gm = ctx->saved_data["geom"].toIntVector();
        const auto P = make_pool(gm[0], gm[1], gm[2], gm[3], gm[4], gm[5], gm[6]);
        auto gy = grads[0].contiguous(kCL);
        auto dx = cl_empty({P.N, P.C, P.H, P.W}, gy.options());
        const int err = chai_maxpool_bwd(fp(gy), nullptr, off.data_ptr<uint8_t>(), P, fp(dx), false, cur_stream());
        TORCH_CHECK(err == 0, "chai_maxpool_bwd: CUDA error ", err);
        return {dx, at::Tensor(), at::Tensor(), at::Tensor()};
    }
};

// y = maxpool(relu(z + bias)) computed as relu(maxpool(z + bias)): the
// full-resolution ReLU output is never written.
struct BiasReluMaxPoolFn : public torch::autograd::Function<BiasReluMaxPoolFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor z_in, at::Tensor bias,
                              int64_t k, int64_t s, int64_t p) {
        auto z = z_in.contiguous(kCL);
        auto [y, off] = pool_fwd(z, bias, k, s, p);
        ctx->save_for_backward({y});
        ctx->saved_data["off"] = off;
        ctx->saved_data["geom"] = std::vector<int64_t>{z.size(0), z.size(1), z.size(2), z.size(3), k, s, p};
        return y;
    }
    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto y = ctx->get_saved_variables()[0];
        auto off = ctx->saved_data["off"].toTensor();
        auto gm = ctx->saved_data["geom"].toIntVector();
        const auto P = make_pool(gm[0], gm[1], gm[2], gm[3], gm[4], gm[5], gm[6]);
        auto gy = grads[0].contiguous(kCL);
        auto dz = cl_empty({P.N, P.C, P.H, P.W}, gy.options());
        int err = chai_maxpool_bwd(fp(gy), fp(y), off.data_ptr<uint8_t>(), P, fp(dz), false, cur_stream());
        TORCH_CHECK(err == 0, "chai_maxpool_bwd: CUDA error ", err);
        // dbias = sum over pooled positions of gy * [y > 0]
        const auto g = make_geom(y, true);
        auto dbias = at::empty({P.C}, y.options());
        auto ws = ws_for(g, y);
        err = chai_bias_relu_bwd(fp(gy), fp(y), g, fp(ws), nullptr, fp(dbias), cur_stream());
        TORCH_CHECK(err == 0, "chai_bias_relu_bwd: CUDA error ", err);
        return {dz, dbias, at::Tensor(), at::Tensor(), at::Tensor()};
    }
};

// Fused Inception block. Branches (W/G/B order b1, b2a, b2b, b3a, b3b, b4):
//   b1 = CBR1x1(x)   b2 = CBR(CBR1x1(x))   b3 = CBR(CBR1x1(x))   b4 = CBR1x1(maxpool3s1p1(x))
// with CBR = conv (no bias, stride 1, "same" padding) -> BN(train) -> ReLU,
// output cat(b1, b2, b3, b4) along channels. The block is one autograd node:
//  - the three 1x1 convolutions that read x run as one convolution (weights
//    concatenated), so their input gradients are summed inside one GEMM
//  - every BN+ReLU reads/writes strided channel windows in place, so the
//    concatenation and the backward slicing never copy
//  - the pool backward kernel accumulates the pool branch's input gradient
//    into the convolution's input gradient (no add kernels)
struct RunStats { std::vector<at::Tensor> rm, rv; };   // non-differentiable

void bn_fwd_win(const float* x, int64_t ldx, float* y, int64_t ldy, int64_t N, int64_t C, int64_t HW,
                const at::Tensor& gamma, const at::Tensor& beta, const at::Tensor& rm,
                const at::Tensor& rv, double mom, double eps, at::Tensor& mean, at::Tensor& invstd,
                const at::TensorOptions& o) {
    chai_geom_t g; g.N = N; g.C = C; g.HW = HW; g.cl = true; g.num_sms = num_sms();
    mean = at::empty({C}, o); invstd = at::empty({C}, o);
    auto ws = at::empty({chai_fused_workspace_floats(g)}, o);
    chai_ld_t ld; ld.x = ldx; ld.y = ldy;
    const int err = chai_bn_relu_fwd(x, nullptr, fp(gamma), fp(beta), fp(rm), fp(rv), (float)mom,
                                     (float)eps, g, fp(ws), fp(mean), fp(invstd), y, cur_stream(), ld);
    TORCH_CHECK(err == 0, "inception bn fwd: CUDA error ", err);
}

void bn_bwd_win(const float* gy, int64_t ldg, const float* y, int64_t ldy, const float* x, int64_t ldx,
                float* dx, int64_t ldd, int64_t N, int64_t C, int64_t HW, const at::Tensor& gamma,
                const at::Tensor& mean, const at::Tensor& invstd, at::Tensor& dgamma, at::Tensor& dbeta,
                const at::TensorOptions& o) {
    chai_geom_t g; g.N = N; g.C = C; g.HW = HW; g.cl = true; g.num_sms = num_sms();
    dgamma = at::empty({C}, o); dbeta = at::empty({C}, o);
    auto ws = at::empty({chai_fused_workspace_floats(g)}, o);
    chai_ld_t ld; ld.g = ldg; ld.y = ldy; ld.x = ldx; ld.d = ldd;
    const int err = chai_bn_relu_bwd(gy, y, x, fp(gamma), fp(mean), fp(invstd), g, fp(ws), nullptr, dx,
                                     fp(dgamma), fp(dbeta), cur_stream(), ld);
    TORCH_CHECK(err == 0, "inception bn bwd: CUDA error ", err);
}

at::Tensor conv_same(const at::Tensor& x, const at::Tensor& w) {
    const int64_t pad = (w.size(2) - 1) / 2;
    return at::convolution(x, w, c10::nullopt, {1, 1}, {pad, pad}, {1, 1}, false, {0, 0}, 1)
        .contiguous(kCL);
}

std::pair<at::Tensor, at::Tensor> conv_same_bwd(const at::Tensor& gout, const at::Tensor& x,
                                                const at::Tensor& w) {
    const int64_t pad = (w.size(2) - 1) / 2;
    auto r = at::convolution_backward(gout, x, w, c10::nullopt, {1, 1}, {pad, pad}, {1, 1}, false,
                                      {0, 0}, 1, {true, true, false});
    return {std::get<0>(r).contiguous(kCL), std::get<1>(r)};
}

struct InceptionFn : public torch::autograd::Function<InceptionFn> {
    static at::Tensor forward(AutogradContext* ctx, at::Tensor x_in, at::TensorList W, at::TensorList G,
                              at::TensorList B, RunStats rs, double mom, double eps) {
        auto x = x_in.contiguous(kCL);
        const auto o = x.options();
        const int64_t N = x.size(0), H = x.size(2), Wd = x.size(3), HW = H * Wd;
        const int64_t c1 = W[0].size(0), c2a = W[1].size(0), c2b = W[2].size(0),
                      c3a = W[3].size(0), c3b = W[4].size(0), c4 = W[5].size(0);
        const int64_t cm = c1 + c2a + c3a, Ct = c1 + c2b + c3b + c4;
        std::vector<at::Tensor> mean(6), invstd(6);

        auto Wm = at::cat({W[0], W[1], W[3]}, 0).contiguous(kCL);   // merged 1x1 head
        auto z = conv_same(x, Wm);                                   // [N, cm, H, W]
        auto out = cl_empty({N, Ct, H, Wd}, o);
        auto y2a = cl_empty({N, c2a, H, Wd}, o), y3a = cl_empty({N, c3a, H, Wd}, o);
        float *zp = fp(z), *op = fp(out);
        bn_fwd_win(zp,            cm, op,      Ct,  N, c1,  HW, G[0], B[0], rs.rm[0], rs.rv[0], mom, eps, mean[0], invstd[0], o);
        bn_fwd_win(zp + c1,       cm, fp(y2a), c2a, N, c2a, HW, G[1], B[1], rs.rm[1], rs.rv[1], mom, eps, mean[1], invstd[1], o);
        bn_fwd_win(zp + c1 + c2a, cm, fp(y3a), c3a, N, c3a, HW, G[3], B[3], rs.rm[3], rs.rv[3], mom, eps, mean[3], invstd[3], o);
        auto z2b = conv_same(y2a, W[2]);
        auto z3b = conv_same(y3a, W[4]);
        auto [p, off] = pool_fwd(x, at::Tensor(), 3, 1, 1);
        auto z4 = conv_same(p, W[5]);
        bn_fwd_win(fp(z2b), c2b, op + c1,             Ct, N, c2b, HW, G[2], B[2], rs.rm[2], rs.rv[2], mom, eps, mean[2], invstd[2], o);
        bn_fwd_win(fp(z3b), c3b, op + c1 + c2b,       Ct, N, c3b, HW, G[4], B[4], rs.rm[4], rs.rv[4], mom, eps, mean[4], invstd[4], o);
        bn_fwd_win(fp(z4),  c4,  op + c1 + c2b + c3b, Ct, N, c4,  HW, G[5], B[5], rs.rm[5], rs.rv[5], mom, eps, mean[5], invstd[5], o);

        ctx->save_for_backward({x_in, W[0], W[1], W[2], W[3], W[4], W[5],
                                G[0], G[1], G[2], G[3], G[4], G[5], out});
        ctx->saved_data["inter"] = std::vector<at::Tensor>{z, y2a, y3a, z2b, z3b, p, off, z4, Wm};
        ctx->saved_data["mean"] = mean;
        ctx->saved_data["invstd"] = invstd;
        return out;
    }

    static tensor_list backward(AutogradContext* ctx, tensor_list grads) {
        auto sv = ctx->get_saved_variables();
        auto x = sv[0].contiguous(kCL);
        const at::Tensor* W = &sv[1];
        const at::Tensor* Gm = &sv[7];
        const at::Tensor& out = sv[13];
        auto I = ctx->saved_data["inter"].toTensorVector();
        const at::Tensor &z = I[0], &y2a = I[1], &y3a = I[2], &z2b = I[3], &z3b = I[4], &p = I[5],
                         &off = I[6], &z4 = I[7], &Wm = I[8];
        auto mean = ctx->saved_data["mean"].toTensorVector();
        auto invstd = ctx->saved_data["invstd"].toTensorVector();
        const auto o = x.options();
        const int64_t N = x.size(0), Cin = x.size(1), H = x.size(2), Wd = x.size(3), HW = H * Wd;
        const int64_t c1 = W[0].size(0), c2a = W[1].size(0), c2b = W[2].size(0),
                      c3a = W[3].size(0), c3b = W[4].size(0), c4 = W[5].size(0);
        const int64_t cm = c1 + c2a + c3a, Ct = c1 + c2b + c3b + c4;
        auto g = grads[0].contiguous(kCL);
        float *gp = fp(g), *op = fp(out);
        std::vector<at::Tensor> dG(6), dB(6);

        // tail BN+ReLU: read gradient/output windows of the concatenation in place
        auto dz2b = cl_empty(z2b.sizes(), o), dz3b = cl_empty(z3b.sizes(), o), dz4 = cl_empty(z4.sizes(), o);
        bn_bwd_win(gp + c1,             Ct, op + c1,             Ct, fp(z2b), c2b, fp(dz2b), c2b, N, c2b, HW, Gm[2], mean[2], invstd[2], dG[2], dB[2], o);
        bn_bwd_win(gp + c1 + c2b,       Ct, op + c1 + c2b,       Ct, fp(z3b), c3b, fp(dz3b), c3b, N, c3b, HW, Gm[4], mean[4], invstd[4], dG[4], dB[4], o);
        bn_bwd_win(gp + c1 + c2b + c3b, Ct, op + c1 + c2b + c3b, Ct, fp(z4),  c4,  fp(dz4),  c4,  N, c4,  HW, Gm[5], mean[5], invstd[5], dG[5], dB[5], o);
        auto [dy2a, dW2b] = conv_same_bwd(dz2b, y2a, W[2]);
        auto [dy3a, dW3b] = conv_same_bwd(dz3b, y3a, W[4]);
        auto [dp, dW4] = conv_same_bwd(dz4, p, W[5]);

        // head BN+ReLU: each branch writes its window of the merged gradient
        auto dz = cl_empty({N, cm, H, Wd}, o);
        float *dzp = fp(dz), *zp = fp(z);
        bn_bwd_win(gp,        Ct,  op,       Ct,  zp,            cm, dzp,            cm, N, c1,  HW, Gm[0], mean[0], invstd[0], dG[0], dB[0], o);
        bn_bwd_win(fp(dy2a),  c2a, fp(y2a),  c2a, zp + c1,       cm, dzp + c1,       cm, N, c2a, HW, Gm[1], mean[1], invstd[1], dG[1], dB[1], o);
        bn_bwd_win(fp(dy3a),  c3a, fp(y3a),  c3a, zp + c1 + c2a, cm, dzp + c1 + c2a, cm, N, c3a, HW, Gm[3], mean[3], invstd[3], dG[3], dB[3], o);
        auto [dx, dWm] = conv_same_bwd(dz, x, Wm);

        // pool branch: gradient gathered and accumulated into dx in place
        const auto P = make_pool(N, Cin, H, Wd, 3, 1, 1);
        const int err = chai_maxpool_bwd(fp(dp), nullptr, off.data_ptr<uint8_t>(), P, fp(dx), true, cur_stream());
        TORCH_CHECK(err == 0, "inception pool bwd: CUDA error ", err);

        auto dWs = dWm.split_with_sizes({c1, c2a, c3a}, 0);
        tensor_list r{dx, dWs[0], dWs[1], dW2b, dWs[2], dW3b, dW4};
        for (int k = 0; k < 6; ++k) r.push_back(dG[k]);
        for (int k = 0; k < 6; ++k) r.push_back(dB[k]);
        r.push_back(at::Tensor());   // rs
        r.push_back(at::Tensor());   // momentum
        r.push_back(at::Tensor());   // eps
        return r;
    }
};
#endif  // CHAI_FUSED_CUDA
}  // namespace

// y = maxpool2d(x) (floor mode, dilation 1).
extern "C" bridge_tensor_t bridge_max_pool2d_fused(bridge_tensor_t input, int k, int s, int p) {
    const at::Tensor& x = bridge_to_torch(input);
#ifdef CHAI_FUSED_CUDA
    if (pool_ok(x, k, s, p)) return torch_to_bridge(MaxPoolFn::apply(x, (int64_t)k, (int64_t)s, (int64_t)p));
#endif
    return torch_to_bridge(at::max_pool2d(x, {k, k}, {s, s}, {p, p}));
}

// y = maxpool2d(relu(z + bias.view(1,C,1,1))): bias-free conv -> bias -> ReLU -> pool.
extern "C" bridge_tensor_t bridge_bias_relu_max_pool2d(bridge_tensor_t input, bridge_tensor_t bias,
                                                       int k, int s, int p) {
    const at::Tensor& z = bridge_to_torch(input);
    const at::Tensor& b = bridge_to_torch(bias);
#ifdef CHAI_FUSED_CUDA
    if (pool_ok(z, k, s, p) && chan_vec_ok(b, z))
        return torch_to_bridge(BiasReluMaxPoolFn::apply(z, b, (int64_t)k, (int64_t)s, (int64_t)p));
#endif
    return torch_to_bridge(at::max_pool2d(at::relu(z + b.view({1, -1, 1, 1})), {k, k}, {s, s}, {p, p}));
}

// y = relu(x @ w^T + b) as a bias-free GEMM followed by one bias+ReLU kernel.
extern "C" bridge_tensor_t bridge_linear_relu(bridge_tensor_t input, bridge_tensor_t weight,
                                              bridge_tensor_t bias) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& w = bridge_to_torch(weight);
    const at::Tensor& b = bridge_to_torch(bias);
#ifdef CHAI_FUSED_CUDA
    if (x.dim() >= 2 && x.is_cuda() && x.scalar_type() == at::kFloat && g_fused_ops_enabled) {
        // [..., K] -> [M, K] rows; the [M, F] GEMM output is handed to the
        // bias+ReLU kernels as NHWC [M, F, 1, 1] (force_cl), so dbias uses the
        // coalesced row reduction (ATen classifies the view as NCHW, whose
        // per-channel reduction would read at stride F).
        auto y = at::mm(x.reshape({-1, x.size(-1)}), w.t());
        const int64_t M = y.size(0), F = y.size(1);
        auto y4 = y.view({M, F, 1, 1});
        auto osz = x.sizes().vec();
        osz.back() = F;
        if (fusable(y4) && chan_vec_ok(b, y4))
            return torch_to_bridge(FusedBiasReluFn::apply(y4, b, true).reshape(osz));
        return torch_to_bridge(at::relu(y + b).reshape(osz));
    }
#endif
    return torch_to_bridge(at::relu(torch::nn::functional::linear(x, w, b)));
}

// cat([x, c], 1) whose x-gradient is handed to the fused BN that also reads x
// (DenseNet layer output). Plain at::cat when not fusable.
extern "C" bridge_tensor_t bridge_cat_side(bridge_tensor_t a, bridge_tensor_t b) {
    const at::Tensor& x = bridge_to_torch(a);
    const at::Tensor& c = bridge_to_torch(b);
#ifdef CHAI_FUSED_CUDA
    if (fusable(x) && fusable(c) && x.requires_grad() && at::GradMode::is_enabled())
        return torch_to_bridge(DenseCatFn::apply(x, c));
#endif
    return torch_to_bridge(at::cat({x, c}, 1));
}

// 2x2 / stride-2 average pool (no padding). Custom NHWC kernels when x is a
// channels-last fp32 CUDA tensor with even H, W and C % 4 == 0.
extern "C" bridge_tensor_t bridge_avg_pool2x2(bridge_tensor_t input) {
    const at::Tensor& x = bridge_to_torch(input);
#ifdef CHAI_FUSED_CUDA
    if (fusable(x) && x.suggest_memory_format() == at::MemoryFormat::ChannelsLast &&
        x.size(2) % 2 == 0 && x.size(3) % 2 == 0 && x.size(1) % 4 == 0)
        return torch_to_bridge(AvgPool2Fn::apply(x));
#endif
    return torch_to_bridge(at::avg_pool2d(x, {2, 2}, {2, 2}, {0, 0}));
}

// Self-attention projections q, k, v = x Wq^T + bq, x Wk^T + bk, x Wv^T + bv
// (QkvFn when fusable; otherwise three ATen linears).
extern "C" void bridge_qkv_proj(bridge_tensor_t input, bridge_tensor_t wq, bridge_tensor_t wk,
                                bridge_tensor_t wv, bridge_tensor_t bq, bridge_tensor_t bk,
                                bridge_tensor_t bv, bridge_tensor_t* q_out, bridge_tensor_t* k_out,
                                bridge_tensor_t* v_out) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor *W[3] = {&bridge_to_torch(wq), &bridge_to_torch(wk), &bridge_to_torch(wv)};
    const at::Tensor *Bs[3] = {&bridge_to_torch(bq), &bridge_to_torch(bk), &bridge_to_torch(bv)};
    bridge_tensor_t* out[3] = {q_out, k_out, v_out};
#ifdef CHAI_FUSED_CUDA
    bool ok = g_fused_ops_enabled && x.is_cuda() && x.scalar_type() == at::kFloat && x.dim() >= 2 &&
              x.numel() > 0 && x.numel() < (int64_t(1) << 31);
    for (int i = 0; i < 3 && ok; ++i)
        ok = W[i]->dim() == 2 && W[i]->size(1) == x.size(-1) && W[i]->size(0) == W[0]->size(0) &&
             W[i]->size(0) % 4 == 0 && W[i]->scalar_type() == at::kFloat && Bs[i]->dim() == 1 &&
             Bs[i]->numel() == W[i]->size(0) && Bs[i]->scalar_type() == at::kFloat;
    if (ok) {
        auto o = QkvFn::apply(x, *W[0], *W[1], *W[2], *Bs[0], *Bs[1], *Bs[2]);
        for (int i = 0; i < 3; ++i) *out[i] = torch_to_bridge(o[i]);
        return;
    }
#endif
    for (int i = 0; i < 3; ++i) *out[i] = torch_to_bridge(torch::nn::functional::linear(x, *W[i], *Bs[i]));
}

// Pre-LN residual add + LayerNorm over the last dim: s = x + (d [+ bias]),
// returns y = LN(s) (gamma/beta/bias handles may be empty); s is written to
// *s_out when non-null. Fused (AddLnFn) for contiguous fp32 CUDA rows with
// D % 4 == 0 and D <= 1024; otherwise the same math with ATen ops.
extern "C" bridge_tensor_t bridge_add_layer_norm(bridge_tensor_t input, bridge_tensor_t delta,
                                                 bridge_tensor_t bias, bridge_tensor_t weight,
                                                 bridge_tensor_t ln_bias, double eps,
                                                 bridge_tensor_t* s_out) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& d = bridge_to_torch(delta);
    const at::Tensor b = opt_handle(bias), g = opt_handle(weight), be = opt_handle(ln_bias);
    const int64_t D = x.size(-1);
#ifdef CHAI_FUSED_CUDA
    auto vec_ok = [&](const at::Tensor& v) {
        return !v.defined() || (v.device() == x.device() && v.scalar_type() == at::kFloat &&
                                v.is_contiguous() && v.numel() == D &&
                                (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u) == 0);
    };
    auto rows_ok = [&](const at::Tensor& v) {
        return v.is_cuda() && v.scalar_type() == at::kFloat && v.is_contiguous() &&
               (reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u) == 0;
    };
    if (g_fused_ops_enabled && chai_add_ln_supported(D) && x.sizes() == d.sizes() && rows_ok(x) &&
        rows_ok(d) && x.numel() > 0 && x.numel() < (int64_t(1) << 31) && vec_ok(b) && vec_ok(g) && vec_ok(be)) {
        auto o = AddLnFn::apply(x, d, opt(b), opt(g), opt(be), eps);
        if (s_out) *s_out = torch_to_bridge(o[0]);
        return torch_to_bridge(o[1]);
    }
#endif
    auto s = x + (b.defined() ? d + b : d);
    auto y = at::layer_norm(s, {D}, g, be, eps);
    if (s_out) *s_out = torch_to_bridge(s);
    return torch_to_bridge(y);
}

// Fused Inception block (see InceptionFn). w/g/b/rm/rv: 6 handles each, order
// b1, b2a, b2b, b3a, b3b, b4 (conv weights / BN gamma / beta / running stats).
extern "C" bridge_tensor_t bridge_inception_fused(
    bridge_tensor_t input, const bridge_tensor_t* w, const bridge_tensor_t* g,
    const bridge_tensor_t* b, const bridge_tensor_t* rm, const bridge_tensor_t* rv,
    bool training, double momentum, double eps
) {
    const at::Tensor& x = bridge_to_torch(input);
    std::vector<at::Tensor> W, G, B, RM, RV;
    for (int k = 0; k < 6; ++k) {
        W.push_back(bridge_to_torch(w[k]));  G.push_back(bridge_to_torch(g[k]));
        B.push_back(bridge_to_torch(b[k]));  RM.push_back(bridge_to_torch(rm[k]));
        RV.push_back(bridge_to_torch(rv[k]));
    }
#ifdef CHAI_FUSED_CUDA
    bool ok = training && fusable(x) && x.suggest_memory_format() == kCL &&
              x.size(2) >= 3 && x.size(3) >= 3;
    for (int k = 0; k < 6 && ok; ++k) {
        const int64_t c = W[k].size(0), kk = W[k].size(2);
        ok = W[k].is_cuda() && W[k].scalar_type() == at::kFloat && W[k].size(3) == kk && kk % 2 == 1;
        for (const at::Tensor* t : {&G[k], &B[k], &RM[k], &RV[k]})
            ok = ok && t->is_cuda() && t->scalar_type() == at::kFloat && t->is_contiguous() && t->numel() == c;
    }
    if (ok) ok = W[0].size(2) == 1 && W[1].size(2) == 1 && W[3].size(2) == 1 && W[5].size(2) == 1 &&
                 W[2].size(1) == W[1].size(0) && W[4].size(1) == W[3].size(0);
    if (ok) {
        RunStats rs{RM, RV};
        return torch_to_bridge(InceptionFn::apply(x, at::TensorList(W), at::TensorList(G),
                                                  at::TensorList(B), rs, momentum, eps));
    }
#endif
    auto cbr = [&](const at::Tensor& in, int k) {
        const int64_t pad = (W[k].size(2) - 1) / 2;
        auto zz = torch::conv2d(in, W[k], {}, 1, pad);
        return at::relu(at::batch_norm(zz, G[k], B[k], RM[k], RV[k], training, momentum, eps, g_bn_cudnn));
    };
    auto o1 = cbr(x, 0);
    auto o2 = cbr(cbr(x, 1), 2);
    auto o3 = cbr(cbr(x, 3), 4);
    auto o4 = cbr(at::max_pool2d(x, {3, 3}, {1, 1}, {1, 1}), 5);
    return torch_to_bridge(at::cat({o1, o2, o3, o4}, 1));
}

// Copy of a 4-D tensor in channels_last (NHWC) storage (inputs/activations).
extern "C" bridge_tensor_t bridge_to_channels_last(bridge_tensor_t t) {
    const at::Tensor& x = bridge_to_torch(t);
    if (x.dim() != 4) return torch_to_bridge(x);
    return torch_to_bridge(x.contiguous(at::MemoryFormat::ChannelsLast));
}

// In-place re-layout of a 4-D parameter to channels_last, keeping the same
// leaf Variable (== `p.data = p.data.contiguous(channels_last)` in PyTorch,
// i.e. what nn.Module.to(memory_format=torch.channels_last) does).
extern "C" void bridge_param_to_channels_last(bridge_tensor_t t) {
    at::Tensor& p = bridge_to_torch(t);
    if (p.dim() != 4) return;
    torch::NoGradGuard ng;
    p.set_data(p.detach().contiguous(at::MemoryFormat::ChannelsLast));
}

// Cast a tensor's storage in place to float64 (to_double) or back to float32,
// keeping its layout. fp32 -> fp64 -> fp32 is exact; used for an fp64
// reference forward pass in the fusion end-to-end test.
// The tensor's .grad is dropped (its dtype would not match).
extern "C" void bridge_param_set_double(bridge_tensor_t t, bool_t to_double) {
    at::Tensor& p = bridge_to_torch(t);
    torch::NoGradGuard ng;
    p.mutable_grad() = at::Tensor();
    p.set_data(p.detach().to(to_double ? at::kDouble : at::kFloat));
}

// Test support. bridge_manual_seed seeds every generator. bridge_grads_flat
// returns the gradients of n tensors as one flat float64 vector (zeros where a
// grad is missing). bridge_rel_diff returns ||a - b|| / ||b||.
extern "C" void bridge_manual_seed(int64_t seed) { torch::manual_seed((uint64_t)seed); }
// TF32 tensor-core math for cuDNN convolutions and cuBLAS matmuls (libtorch
// defaults: cuDNN on, matmul off). Off = true fp32, for numerical tests.
extern "C" void bridge_set_tf32(bool_t enabled) {
    at::globalContext().setAllowTF32CuDNN(enabled != 0);
    at::globalContext().setAllowTF32CuBLAS(enabled != 0);
}
extern "C" bridge_tensor_t bridge_grads_flat(const bridge_tensor_t* ts, int n) {
    std::vector<at::Tensor> parts;
    for (int i = 0; i < n; ++i) {
        bridge_tensor_t t = ts[i];
        const at::Tensor& p = bridge_to_torch(t);
        const auto& g = p.grad();
        parts.push_back(g.defined() ? g.detach().reshape(-1).to(at::kDouble)
                                    : at::zeros({p.numel()}, p.options().dtype(at::kDouble)));
    }
    return torch_to_bridge(at::cat(parts));
}
// Per-tensor ||a_i - b_i|| / ||b_i|| and ||b_i|| over flat vectors laid out as
// by bridge_grads_flat(ts, n). sizes[4*i..4*i+3] receives tensor i's first four
// sizes, 0 past its last dimension (for locating the layer).
extern "C" void bridge_rel_diff_parts(bridge_tensor_t a, bridge_tensor_t b, const bridge_tensor_t* ts,
                                      int n, double* rel, double* norm_b, int64_t* sizes) {
    const at::Tensor& x = bridge_to_torch(a);
    const at::Tensor& y = bridge_to_torch(b);
    int64_t off = 0;
    for (int i = 0; i < n; ++i) {
        bridge_tensor_t t = ts[i];
        const at::Tensor& p = bridge_to_torch(t);
        const int64_t k = p.numel();
        auto xs = x.narrow(0, off, k), ys = y.narrow(0, off, k);
        norm_b[i] = ys.norm().item<double>();
        rel[i] = ((xs - ys).norm() / ys.norm().clamp_min(1e-300)).item<double>();
        for (int d = 0; d < 4; ++d) sizes[4 * i + d] = d < p.dim() ? p.size(d) : 0;
        off += k;
    }
}
extern "C" double bridge_rel_diff(bridge_tensor_t a, bridge_tensor_t b) {
    const at::Tensor& x = bridge_to_torch(a);
    const at::Tensor& y = bridge_to_torch(b);
    // In double: a float32 clamp at 1e-300 is 0, so a zero b would give 0/0.
    const at::Tensor xd = x.to(at::kDouble), yd = y.to(at::kDouble);
    return ((xd - yd).norm() / yd.norm().clamp_min(1e-300)).item<double>();
}

// RNN (LSTM / GRU) via at::lstm / at::gru.
// Wraps the cuDNN-backed multi-layer RNN so PyTorch nn.LSTM/nn.GRU and ChAI hit
// the identical kernel. `params` is the flat cuDNN-order TensorList:
//   per layer k: [weight_ih_l{k}, weight_hh_l{k}, bias_ih_l{k}, bias_hh_l{k}]
// (drop the two biases per layer when has_biases is false). Gate packing in the
// 4H (LSTM: i,f,g,o) / 3H (GRU: r,z,n) dim matches nn.LSTM/nn.GRU, so weights
// transfer 1:1 for the shared-weight parity test.

static std::vector<at::Tensor> build_tensor_vec(const bridge_tensor_t* ts, uint32_t n) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
        if (ts[i].impl != nullptr) v.push_back(bridge_to_torch(ts[i]));
    return v;
}

extern "C" bridge_rnn_out_t bridge_lstm(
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
    bool batch_first
) {
    const at::Tensor& x = bridge_to_torch(input);
    std::vector<at::Tensor> hx = { bridge_to_torch(h0), bridge_to_torch(c0) };
    std::vector<at::Tensor> ps = build_tensor_vec(params, n_params);
    auto res = at::lstm(x, hx, ps, has_biases, num_layers, dropout,
                        train, bidirectional, batch_first);
    bridge_rnn_out_t out;
    out.output = torch_to_bridge(std::get<0>(res));
    out.hn     = torch_to_bridge(std::get<1>(res));
    out.cn     = torch_to_bridge(std::get<2>(res));
    return out;
}

// Copy src values into dst's storage without autograd tracking and without
// changing dst's identity/requires_grad. Used to load shared weights (parity)
// and checkpoints into existing param tensors.
extern "C" void bridge_copy_into(bridge_tensor_t dst, bridge_tensor_t src) {
    if (dst.impl == nullptr || src.impl == nullptr) return;
    at::Tensor& d = *static_cast<at::Tensor*>(dst.impl);
    const at::Tensor& s = *static_cast<const at::Tensor*>(src.impl);
    torch::NoGradGuard ng;
    d.copy_(s);
}

// Deep copy, detached from autograd: owns fresh storage so it survives as a
// snapshot of a parameter's values (used to re-init two optimizers identically).
extern "C" bridge_tensor_t bridge_clone(bridge_tensor_t bt) {
    if (bt.impl == nullptr) { bridge_tensor_t z; z.impl = nullptr; return z; }
    const at::Tensor& t = *static_cast<const at::Tensor*>(bt.impl);
    return torch_to_bridge(t.detach().clone());
}

// Checkpoint / resume: serialize param tensors and optimizer state via
// torch::save / torch::load.

extern "C" void bridge_save_tensors(const bridge_tensor_t* ts, uint32_t n, const uint8_t* path) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (uint32_t i = 0; i < n; ++i)
        if (ts[i].impl) v.push_back(*static_cast<at::Tensor*>(ts[i].impl));
    torch::save(v, std::string(reinterpret_cast<const char*>(path)));
}

extern "C" void bridge_load_tensors_into(const bridge_tensor_t* ts, uint32_t n, const uint8_t* path) {
    std::vector<at::Tensor> loaded;
    torch::load(loaded, std::string(reinterpret_cast<const char*>(path)));
    torch::NoGradGuard ng;
    uint32_t m = (uint32_t)loaded.size();
    for (uint32_t i = 0; i < n && i < m; ++i)
        if (ts[i].impl)
            static_cast<at::Tensor*>(ts[i].impl)->copy_(loaded[i].to(
                static_cast<at::Tensor*>(ts[i].impl)->device()));
}

extern "C" void bridge_save_optimizer(bridge_optimizer_t opt, const uint8_t* path) {
    if (opt.impl == nullptr) return;
    torch::save(*static_cast<torch::optim::Optimizer*>(opt.impl),
                std::string(reinterpret_cast<const char*>(path)));
}

extern "C" void bridge_load_optimizer(bridge_optimizer_t opt, const uint8_t* path) {
    if (opt.impl == nullptr) return;
    torch::load(*static_cast<torch::optim::Optimizer*>(opt.impl),
                std::string(reinterpret_cast<const char*>(path)));
}

// Precision axis: autocast (mixed precision), FP8 GEMM (Hopper-only), CUDA
// memory stats.

// Mixed-precision autocast region. device_type: 0=CPU, 1=CUDA. dtype_id as in
// parse_dtype_id (1=fp16, 2=bf16). Wrap the forward (and loss) in begin/end;
// keep backward + optimizer outside so master weights/grads stay fp32, the
// standard AMP recipe (no GradScaler needed for bf16).
extern "C" void bridge_autocast_begin(int32_t device_type, int32_t dtype_id) {
#ifdef BRIDGE_HAS_AUTOCAST
    at::DeviceType dt = (device_type == 1) ? at::kCUDA : at::kCPU;
    at::autocast::set_autocast_dtype(dt, parse_dtype_id(dtype_id));
    at::autocast::set_autocast_enabled(dt, true);
#else
    (void)device_type; (void)dtype_id;
#endif
}

extern "C" void bridge_autocast_end(int32_t device_type) {
#ifdef BRIDGE_HAS_AUTOCAST
    at::DeviceType dt = (device_type == 1) ? at::kCUDA : at::kCPU;
    at::autocast::set_autocast_enabled(dt, false);
    at::autocast::clear_cache();
#else
    (void)device_type;
#endif
}

// Peak CUDA caching-allocator bytes on the current device (mirrors
// torch.cuda.max_memory_allocated). Returns 0 on CPU / no-CUDA build.
extern "C" int64_t bridge_cuda_max_mem_allocated(void) {
#ifdef BRIDGE_HAS_CUDA_ALLOCATOR
    if (!torch::hasCUDA()) return 0;
    auto cur = get_current_device();
    if (!cur.is_cuda()) return 0;
    auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(cur.index());
    // allocated_bytes is a StatArray; index 0 is the aggregate pool (the enum
    // StatType moved namespaces across libtorch versions, so use the index).
    return (int64_t)stats.allocated_bytes[0].peak;
#else
    return 0;
#endif
}

extern "C" void bridge_cuda_reset_peak_mem(void) {
#ifdef BRIDGE_HAS_CUDA_ALLOCATOR
    if (!torch::hasCUDA()) return;
    auto cur = get_current_device();
    if (cur.is_cuda())
        c10::cuda::CUDACachingAllocator::resetPeakStats(cur.index());
#endif
}

// FP8 scaled matmul (Hopper sm_90+). a:[M,K] row-major fp8, b:[K,N] col-major
// fp8, tensorwise fp32 scales scale_a/scale_b, out in out_dtype (e.g. bf16).
// Returns impl=NULL (with a stderr message) if not on an FP8-capable GPU.
extern "C" bridge_tensor_t bridge_scaled_mm(
    bridge_tensor_t a, bridge_tensor_t b,
    bridge_tensor_t scale_a, bridge_tensor_t scale_b,
    int32_t out_dtype_id
) {
    bridge_tensor_t nullbt{nullptr, false};
#if defined(BRIDGE_HAS_CUDA)
    if (!torch::hasCUDA()) { std::cerr << "[bridge] scaled_mm: no CUDA\n"; return nullbt; }
    auto cur = get_current_device();
    if (!cur.is_cuda()) { std::cerr << "[bridge] scaled_mm: current device is CPU\n"; return nullbt; }
    auto props = at::cuda::getDeviceProperties(cur.index());
    if (props->major < 9) {
        std::cerr << "[bridge] scaled_mm: FP8 requires Hopper (sm_90+); this GPU is sm_"
                  << props->major << props->minor << "\n";
        return nullbt;
    }
    const at::Tensor& A = bridge_to_torch(a);
    const at::Tensor& B = bridge_to_torch(b);
    const at::Tensor& SA = bridge_to_torch(scale_a);
    const at::Tensor& SB = bridge_to_torch(scale_b);
    auto out = at::_scaled_mm(A, B, SA, SB,
                              /*bias=*/c10::nullopt, /*scale_result=*/c10::nullopt,
                              parse_dtype_id(out_dtype_id), /*use_fast_accum=*/true);
    return torch_to_bridge(std::move(out));
#else
    (void)a; (void)b; (void)scale_a; (void)scale_b; (void)out_dtype_id;
    std::cerr << "[bridge] scaled_mm: CUDA not built\n";
    return nullbt;
#endif
}

extern "C" bridge_rnn_out_t bridge_gru(
    bridge_tensor_t input,
    bridge_tensor_t h0,
    const bridge_tensor_t* params,
    uint32_t n_params,
    bool has_biases,
    int64_t num_layers,
    double dropout,
    bool train,
    bool bidirectional,
    bool batch_first
) {
    const at::Tensor& x = bridge_to_torch(input);
    const at::Tensor& h = bridge_to_torch(h0);
    std::vector<at::Tensor> ps = build_tensor_vec(params, n_params);
    auto res = at::gru(x, h, ps, has_biases, num_layers, dropout,
                       train, bidirectional, batch_first);
    bridge_rnn_out_t out;
    out.output = torch_to_bridge(std::get<0>(res));
    out.hn     = torch_to_bridge(std::get<1>(res));
    out.cn.impl = nullptr;   // GRU has no cell state
    out.cn.was_freed = false;
    return out;
}

#include <tinystories.hpp>

extern "C" void run_tiny_stories(void) {
    tinystories::run_tinystories();
}