// Distributed data-parallel training for ChAI (CUDA builds only).
//
// ChAI drives PyTorch's own C++ DDP engine: a c10d::ProcessGroup with the NCCL
// backend, built as torch.distributed.init_process_group("nccl") builds it, and
// c10d::Reducer, the engine behind DistributedDataParallel (gradient buckets,
// all-reduce launched from autograd hooks during backward, bucket rebuild after
// the first iteration). The bridge_ddp_* calls mirror DDP.__init__,
// _pre_forward and _post_forward of torch 2.6 with DDP's defaults.
//
// Ranks are threads of one process (one Chapel task per GPU, in-process
// HashStore) or separate processes (TCPStore). Each rank binds its thread to
// its GPU (cudaSetDevice), as PyTorch scripts do with torch.cuda.set_device.

#include <torch/torch.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/Parallel.h>
#include <ATen/detail/CUDAHooksInterface.h>

#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/comm.hpp>
#include <torch/csrc/distributed/c10d/logger.hpp>
#include <torch/csrc/distributed/c10d/reducer.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <sched.h>
#include <unordered_set>
#include <vector>

#include "bridge.h"

// defined in bridge.cpp
at::Tensor& bridge_to_torch(bridge_tensor_t& bt);
const at::Tensor& bridge_to_torch(const bridge_tensor_t& bt);

namespace {

// DDP constants (torch/nn/parallel/distributed.py, torch 2.6).
constexpr size_t kBroadcastBucketBytes = size_t(250) * 1024 * 1024;   // self.broadcast_bucket_size
constexpr auto kNcclTimeout = std::chrono::minutes(10);                // default_pg_nccl_timeout

// CHAI_NCCL_TIMEOUT_SECONDS if set (bench_models_ddp.py reads it too), else DDP's default
std::chrono::milliseconds nccl_timeout() {
    const char* text = std::getenv("CHAI_NCCL_TIMEOUT_SECONDS");
    const long seconds = text ? std::strtol(text, nullptr, 10) : 0;
    if (seconds > 0) return std::chrono::seconds(seconds);
    return kNcclTimeout;
}

struct DistStore {
    c10::intrusive_ptr<c10d::Store> store;
};

struct DistPG {
    c10::intrusive_ptr<c10d::ProcessGroup> pg;
    int rank = 0, world = 1, device = 0;
};

struct DDPState {
    c10::intrusive_ptr<c10d::ProcessGroup> pg;
    std::shared_ptr<c10d::Reducer> reducer;
    std::shared_ptr<c10d::Logger> logger;
    std::vector<at::Tensor> params, buffers;
    bool broadcast_buffers = true;
    bool require_forward_param_sync = true;
    int device = 0;
};

[[noreturn]] void dist_fail(const char* fn, const char* what) {
    std::fprintf(stderr, "[bridge dist] %s failed: %s\n", fn, what);
    std::fflush(stderr);
    std::abort();     // a failed rank must not leave the others waiting in NCCL
}

#define DIST_TRY try {
#define DIST_CATCH                                                      \
    } catch (const std::exception& e) { dist_fail(__func__, e.what()); } \
    catch (...) { dist_fail(__func__, "unknown exception"); }

std::vector<at::Tensor> to_vec(const bridge_tensor_t* ts, int64_t n) {
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (int64_t i = 0; i < n; ++i) v.push_back(bridge_to_torch(ts[i]));
    return v;
}

DistPG* as_pg(bridge_dist_pg_t p) {
    if (!p.impl) dist_fail("process group", "null handle");
    return static_cast<DistPG*>(p.impl);
}

// The process's CPU set when the library is loaded, before the Chapel tasking
// layer (qthreads) pins each worker thread to one core.
cpu_set_t g_initial_cpus;
bool g_have_initial_cpus = false;
__attribute__((constructor)) void capture_initial_cpus() {
    CPU_ZERO(&g_initial_cpus);
    g_have_initial_cpus = sched_getaffinity(0, sizeof(g_initial_cpus), &g_initial_cpus) == 0;
}

void bind_thread_to(int device) {
    // A rank runs on a Chapel worker thread pinned to one core. Threads that
    // libtorch later starts from it inherit that core: the autograd engine's
    // per-GPU backward threads (created by the first rank to call backward, for
    // every GPU) and NCCL's helper threads. Restore the whole process CPU set
    // first, or every rank's backward pass shares one core.
    if (g_have_initial_cpus) (void)sched_setaffinity(0, sizeof(g_initial_cpus), &g_initial_cpus);
    c10::cuda::set_device(static_cast<c10::DeviceIndex>(device));
    bridge_set_thread_device(device + 1);     // bridge encoding: 1 = cuda:0
}

} // namespace

// for the Chapel-native engine (dist_native.cpp): same binding as the c10d path
void chai_dist_bind_thread_to(int device) { bind_thread_to(device); }

extern "C" {

// Library versions and runtime settings
void bridge_dist_library_versions(char* out, int32_t capacity) {
    if (!out || capacity <= 0) return;
    std::string versions = "nccl=" + c10d::getNcclVersion() +
        ";cudnn=" + std::to_string(at::detail::getCUDAHooks().versionCuDNN()) +
        ";cudart=" + std::to_string(at::detail::getCUDAHooks().versionCUDART());
    std::snprintf(out, static_cast<size_t>(capacity), "%s", versions.c_str());
}

void bridge_dist_runtime_settings(char* out, int32_t capacity) {
    if (!out || capacity <= 0) return;
    std::snprintf(out, static_cast<size_t>(capacity), "tf32_matmul=%d;tf32_cudnn=%d;libtorch_threads=%d",
                  at::globalContext().allowTF32CuBLAS() ? 1 : 0,
                  at::globalContext().allowTF32CuDNN() ? 1 : 0, at::get_num_threads());
}

// Stores
bridge_dist_store_t bridge_dist_store_hash(void) {
    DIST_TRY
    auto* s = new DistStore{c10::make_intrusive<c10d::HashStore>()};
    return bridge_dist_store_t{s};
    DIST_CATCH
}

bridge_dist_store_t bridge_dist_store_tcp(const char* host, int32_t port, int32_t world_size,
                                          bool_t is_server, int32_t timeout_s) {
    DIST_TRY
    c10d::TCPStoreOptions o;
    o.port = static_cast<std::uint16_t>(port);
    o.isServer = is_server != 0;
    o.numWorkers = static_cast<std::size_t>(world_size);
    o.waitWorkers = true;
    o.timeout = std::chrono::seconds(timeout_s);
    auto* s = new DistStore{c10::make_intrusive<c10d::TCPStore>(std::string(host), o)};
    return bridge_dist_store_t{s};
    DIST_CATCH
}

void bridge_dist_store_free(bridge_dist_store_t s) {
    delete static_cast<DistStore*>(s.impl);
}

// raw key/value access (bootstrap of the Chapel-native engine's NCCL id)
void bridge_dist_store_set(bridge_dist_store_t s, const char* key, const uint8_t* value, int64_t n) {
    DIST_TRY
    if (!s.impl) dist_fail(__func__, "null store");
    static_cast<DistStore*>(s.impl)->store->set(std::string(key), std::vector<uint8_t>(value, value + n));
    DIST_CATCH
}

// blocks until `key` is set (store timeout)
void bridge_dist_store_get(bridge_dist_store_t s, const char* key, uint8_t* out, int64_t n) {
    DIST_TRY
    if (!s.impl) dist_fail(__func__, "null store");
    auto v = static_cast<DistStore*>(s.impl)->store->get(std::string(key));
    if (static_cast<int64_t>(v.size()) != n) dist_fail(__func__, "value size mismatch");
    std::memcpy(out, v.data(), static_cast<size_t>(n));
    DIST_CATCH
}

// Process group. Same construction as torch.distributed.init_process_group("nccl")
// for the default group (distributed_c10d._new_process_group_helper, torch 2.6).
bridge_dist_pg_t bridge_dist_pg_nccl(bridge_dist_store_t s, int32_t rank, int32_t world_size,
                                     int32_t device_index) {
    DIST_TRY
    if (!s.impl) dist_fail(__func__, "null store");
    bind_thread_to(device_index);
    auto base = static_cast<DistStore*>(s.impl)->store;
    const std::string group_name = "0";            // name of the default group
    auto prefix = c10::make_intrusive<c10d::PrefixStore>(group_name + "/", base);
    auto pg = c10::make_intrusive<c10d::ProcessGroup>(prefix, rank, world_size);
    pg->setDefaultBackend(c10d::ProcessGroup::BackendType::NCCL);

    auto opts = c10d::ProcessGroupNCCL::Options::create();
    opts->is_high_priority_stream = false;
    opts->timeout = nccl_timeout();
    opts->group_name = group_name;
    auto backend_store = c10::make_intrusive<c10d::PrefixStore>("cuda/", prefix);
    auto nccl = c10::make_intrusive<c10d::ProcessGroupNCCL>(backend_store, rank, world_size, opts);
    nccl->setSequenceNumberForGroup();
    pg->setBackend(c10::DeviceType::CUDA, c10d::ProcessGroup::BackendType::NCCL, nccl);
    pg->setGroupName(group_name);
    pg->setGroupDesc("default_pg");

    auto* h = new DistPG{pg, rank, world_size, device_index};
    return bridge_dist_pg_t{h};
    DIST_CATCH
}

void bridge_dist_pg_free(bridge_dist_pg_t p) {
    auto* h = static_cast<DistPG*>(p.impl);
    if (!h) return;
    try {
        // abort/shutdown so the NCCL watchdog threads exit before teardown
        if (auto b = h->pg->getBackend(c10::DeviceType::CUDA)) {
            if (auto nccl = c10::dynamic_intrusive_pointer_cast<c10d::ProcessGroupNCCL>(b))
                nccl->shutdown();
        }
    } catch (...) {}
    delete h;
}

// One rank per process (torchrun / srun): make `device` this process's GPU for
// every thread, not only the calling one (ChAI default device + CUDA current).
void bridge_dist_bind_process_device(int32_t device) {
    DIST_TRY
    c10::cuda::set_device(static_cast<c10::DeviceIndex>(device));
    bridge_set_default_device(device + 1);
    bridge_set_thread_device(device + 1);
    DIST_CATCH
}

int32_t bridge_dist_rank(bridge_dist_pg_t p)       { return as_pg(p)->rank; }
int32_t bridge_dist_world_size(bridge_dist_pg_t p) { return as_pg(p)->world; }

double bridge_dist_allreduce_scalar(bridge_dist_pg_t p, double value, int32_t op) {
    DIST_TRY
    auto* h = as_pg(p);
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(h->device));
    std::vector<at::Tensor> v{at::full({1}, value,
        at::TensorOptions().dtype(at::kDouble).device(at::kCUDA, h->device))};
    c10d::AllreduceOptions o;
    o.reduceOp = op == 1 ? c10d::ReduceOp::MAX : op == 2 ? c10d::ReduceOp::MIN : c10d::ReduceOp::SUM;
    h->pg->allreduce(v, o)->wait();
    return v[0].item<double>();
    DIST_CATCH
}

void bridge_dist_barrier(bridge_dist_pg_t p) {
    (void)bridge_dist_allreduce_scalar(p, 0.0, 0);
}

void bridge_dist_broadcast(bridge_dist_pg_t p, const bridge_tensor_t* ts, int64_t n, int32_t src) {
    DIST_TRY
    auto* h = as_pg(p);
    if (n <= 0) return;                       // broadcast_coalesced asserts on empty input
    at::NoGradGuard ng;
    auto v = to_vec(ts, n);
    c10d::broadcast_coalesced(h->pg, v, kBroadcastBucketBytes, src);
    DIST_CATCH
}

double bridge_dist_max_divergence(bridge_dist_pg_t p, const bridge_tensor_t* ts, int64_t n) {
    DIST_TRY
    auto* h = as_pg(p);
    if (n <= 0) return 0.0;                   // nothing to compare (same on every rank)
    at::NoGradGuard ng;
    auto mine = to_vec(ts, n);
    std::vector<at::Tensor> ref;
    ref.reserve(mine.size());
    for (auto& t : mine) ref.push_back(t.detach().clone());
    c10d::broadcast_coalesced(h->pg, ref, kBroadcastBucketBytes, 0);
    double m = 0.0;
    for (size_t i = 0; i < mine.size(); ++i)
        m = std::max(m, (mine[i].detach().to(at::kDouble) - ref[i].to(at::kDouble)).abs().max().item<double>());
    return bridge_dist_allreduce_scalar(p, m, 1);
    DIST_CATCH
}

void bridge_tensors_copy_(const bridge_tensor_t* dst, const bridge_tensor_t* src, int64_t n) {
    DIST_TRY
    at::NoGradGuard ng;
    for (int64_t i = 0; i < n; ++i) {
        at::Tensor d = bridge_to_torch(dst[i]);
        d.copy_(bridge_to_torch(src[i]));
    }
    DIST_CATCH
}

// DDP. DistributedDataParallel.__init__ with defaults: device_ids=[device],
// broadcast_buffers, bucket_cap_mb=None (25 MB, first bucket 1 MB),
// find_unused_parameters=False, static_graph=False, no SyncBatchNorm.
bridge_ddp_t bridge_ddp_create(bridge_dist_pg_t p,
                               const bridge_tensor_t* params, int64_t n_params,
                               const bridge_tensor_t* buffers, int64_t n_buffers,
                               double bucket_cap_mb, bool_t broadcast_buffers,
                               bool_t gradient_as_bucket_view, bool_t capture_ready) {
    DIST_TRY
    auto* h = as_pg(p);
    bind_thread_to(h->device);
    // CUDA-graph capture of the DDP step: as in PyTorch's recipe, DDP is built in
    // a side-stream context. Each AccumulateGrad node held by the Reducer
    // records the stream current at its creation. Built on the legacy default
    // stream, backward would run them there and capture fails ("operation would
    // make the legacy stream depend on a capturing blocking stream"). Eager runs
    // keep the stock default.
    std::optional<c10::cuda::CUDAStreamGuard> side_guard;
    c10::cuda::CUDAStream caller = c10::cuda::getCurrentCUDAStream(h->device);
    if (capture_ready) {
        auto side = c10::cuda::getStreamFromPool(false, h->device);
        at::cuda::CUDAEvent ev;
        ev.record(caller);
        ev.block(side);                               // s.wait_stream(current)
        side_guard.emplace(side);
    }
    auto* d = new DDPState();
    d->pg = h->pg;
    d->device = h->device;
    // DDP keeps each shared tensor once and only parameters that need grad
    // (_build_params_for_reducer); named_buffers() dedups the same way.
    auto dedup = [](std::vector<at::Tensor> in, bool need_grad) {
        std::vector<at::Tensor> out;
        std::unordered_set<const void*> seen;
        for (auto& t : in)
            if ((!need_grad || t.requires_grad()) && seen.insert(t.unsafeGetTensorImpl()).second)
                out.push_back(t);
        return out;
    };
    d->params = dedup(to_vec(params, n_params), true);
    d->buffers = dedup(to_vec(buffers, n_buffers), false);
    d->broadcast_buffers = broadcast_buffers != 0;

    // _verify_param_shape_across_processes + _sync_module_states (from rank 0)
    c10d::verify_params_across_processes(d->pg, d->params, std::nullopt);
    {
        at::NoGradGuard ng;
        std::vector<at::Tensor> states = d->params;
        if (d->broadcast_buffers)
            states.insert(states.end(), d->buffers.begin(), d->buffers.end());
        if (!states.empty())
            c10d::broadcast_coalesced(d->pg, states, kBroadcastBucketBytes, 0);
    }

    // _ddp_init_helper: one bucket first (find_unused_parameters=False), the
    // Reducer rebuilds 1 MB + 25 MB buckets in gradient-ready order after the
    // first backward. bucket_cap_mb <= 0 means DDP's default.
    const bool cap_default = bucket_cap_mb <= 0.0;
    const int64_t cap_bytes = cap_default ? int64_t(c10d::kDefaultBucketBytesCap)
                                          : int64_t(bucket_cap_mb * 1024.0 * 1024.0);
    const std::vector<bool> sparse(d->params.size(), false);
    auto [bucket_indices, per_bucket_limits] = c10d::compute_bucket_assignment_by_size(
        d->params, {std::numeric_limits<size_t>::max()}, sparse);
    std::reverse(bucket_indices.begin(), bucket_indices.end());
    std::reverse(per_bucket_limits.begin(), per_bucket_limits.end());
    d->reducer = std::make_shared<c10d::Reducer>(
        d->params, std::move(bucket_indices), per_bucket_limits, d->pg, sparse,
        cap_bytes, /*find_unused_parameters=*/false, gradient_as_bucket_view != 0,
        std::unordered_map<size_t, std::string>{},
        cap_default ? int64_t(c10d::kDefaultFirstBucketBytes) : cap_bytes);
    d->logger = std::make_shared<c10d::Logger>(d->reducer);
    d->reducer->set_logger(d->logger);
    d->logger->set_construction_data_and_log("ChAI", {d->device}, d->device,
                                             d->broadcast_buffers, false, false);
    if (side_guard) {
        at::cuda::CUDAEvent ev;
        ev.record(c10::cuda::getCurrentCUDAStream(h->device));
        side_guard.reset();
        ev.block(caller);                             // current.wait_stream(s)
    }
    return bridge_ddp_t{d};
    DIST_CATCH
}

void bridge_ddp_pre_forward(bridge_ddp_t h) {
    DIST_TRY
    auto* d = static_cast<DDPState*>(h.impl);
    if (at::GradMode::is_enabled()) {
        d->logger->set_runtime_stats_and_log();
        d->reducer->prepare_for_forward();
        (void)d->reducer->rebuild_buckets();
    }
    if (d->require_forward_param_sync && d->broadcast_buffers && !d->buffers.empty()) {
        at::NoGradGuard ng;
        c10d::broadcast_coalesced(d->pg, d->buffers, kBroadcastBucketBytes, 0);
    }
    DIST_CATCH
}

void bridge_ddp_post_forward(bridge_ddp_t h) {
    DIST_TRY
    auto* d = static_cast<DDPState*>(h.impl);
    if (at::GradMode::is_enabled()) {
        d->require_forward_param_sync = true;
        d->reducer->prepare_for_backward({});
    } else {
        d->require_forward_param_sync = false;
    }
    DIST_CATCH
}

int64_t bridge_ddp_num_buckets(bridge_ddp_t h) {
    DIST_TRY
    auto* d = static_cast<DDPState*>(h.impl);
    return static_cast<int64_t>(d->reducer->get_grad_buckets(false).size());
    DIST_CATCH
}

void bridge_ddp_free(bridge_ddp_t h) {
    auto* d = static_cast<DDPState*>(h.impl);
    if (!d) return;
    d->logger.reset();
    d->reducer.reset();
    delete d;
}

} // extern "C"
