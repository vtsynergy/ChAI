// Chapel-native data parallelism for ChAI (CUDA builds only).
//
// The c10d path (dist.cpp) hands the DDP engine to libtorch's Reducer. Here the
// engine lives in Chapel (NativeDDP in lib/BridgeDist.chpl): bucket membership,
// when each bucket is reduced, and keeping parameters and buffers in sync. This
// file holds only what touches CUDA or NCCL objects:
//   * one NCCL communicator per rank (ncclCommInitRank; the Chapel side
//     exchanges the 128-byte unique id), scalar all-reduce and broadcast;
//   * per-bucket gradient averaging on a dedicated communication stream: one
//     multi-tensor copy into a flat buffer, in-place ncclAllReduce with ncclAvg,
//     copy back.
// NCCL is the copy statically linked into libtorch_cuda (2.21.5, the release
// PyTorch's own DDP uses).
//
// Stream protocol for one step (all on the rank's GPU):
//   arm            (overlap; after forward, before backward) reset the
//                  per-bucket countdowns and hook each gradient accumulator of
//                  this step's graph, once per accumulator.
//   [backward]     (overlap) each hook counts its bucket down. The bucket's
//                  last gradient records the bucket's ready event on the stream
//                  it runs on.
//   grads_ready    (no overlap) one event on the compute stream after backward.
//   reduce_bucket  per bucket, enqueued on the comm stream in bucket order
//                  (every rank issues the same collectives in the same order)
//                  after waiting on that bucket's ready event, so an early
//                  bucket's all-reduce runs while later layers are still in
//                  their backward pass. The hooks only signal readiness; bucket
//                  membership and order are decided in Chapel.
//   finish         the compute stream waits for the comm stream, so the
//                  optimizer sees averaged gradients.
// The same calls work inside CUDA-graph capture: the comm stream joins the
// capture through the event wait and rejoins through the finish wait.

#include <torch/torch.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAEvent.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/function_hook.h>
#include <torch/csrc/autograd/variable.h>

#include <nccl.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <thread>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

#include "bridge.h"

// defined in bridge.cpp / dist.cpp
at::Tensor& bridge_to_torch(bridge_tensor_t& bt);
const at::Tensor& bridge_to_torch(const bridge_tensor_t& bt);
void chai_dist_bind_thread_to(int device);

namespace {

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void native_fail(const char* fn, const char* what) {
    std::fprintf(stderr, "[bridge native dist] %s failed: %s\n", fn, what);
    std::fflush(stderr);
    std::abort();     // a failed rank must not leave the others waiting in NCCL
}

#define NAT_TRY try {
#define NAT_CATCH                                                         \
    } catch (const std::exception& e) { native_fail(__func__, e.what()); } \
    catch (...) { native_fail(__func__, "unknown exception"); }

#define NCCL_OK(call)                                                     \
    do {                                                                  \
        ncclResult_t r_ = (call);                                         \
        if (r_ != ncclSuccess) native_fail(__func__, ncclGetErrorString(r_)); \
    } while (0)

struct NcclComm {
    ncclComm_t comm = nullptr;
    int rank = 0, world = 1, device = 0;
    at::Tensor scalar;            // one double on the device (scalar all-reduce)
};

struct Bucket {
    std::vector<at::Tensor> params;
    std::vector<at::Tensor> views;  // slices of flat, each laid out like its parameter
    at::Tensor flat;
};

struct NativeDDP {
    NcclComm* c;
    c10::cuda::CUDAStream comm_stream;
    std::vector<Bucket> buckets;
    at::cuda::CUDAEvent grads_ready, comm_done;
    // overlap: per-bucket countdown of gradients still to arrive, the event the
    // last one records, and per parameter the accumulator last hooked
    bool overlap = false;
    std::unique_ptr<std::atomic<int64_t>[]> pending;
    std::vector<at::cuda::CUDAEvent> ready;
    std::vector<at::Tensor> hooked_params;
    std::vector<size_t> hooked_bucket;
    std::vector<at::Tensor> hooked_view;        // param's slice of its bucket (grad_view)
    bool grad_view = false;
    std::vector<std::weak_ptr<torch::autograd::Node>> hooked_acc;
    std::vector<uintptr_t> hook_key;
    std::vector<std::shared_ptr<torch::autograd::Node>> pinned_acc;   // capture_ready
    // Readiness for an issuer on another thread: the last gradient of a bucket
    // records ready[b] first and only then publishes ready_step[b] = step with
    // release ordering, so an issuer that sees the flag also sees the recorded
    // event. step counts arm() calls.
    std::unique_ptr<std::atomic<int64_t>[]> ready_step;
    int64_t step = 0;
    // host times (steady clock, seconds) of each bucket's readiness and issue
    std::unique_ptr<std::atomic<double>[]> ready_time, issue_time;
    // core of the hook that published each bucket (CPU placement probe)
    std::unique_ptr<std::atomic<int32_t>[]> ready_cpu;
    // Race test only. legacy_signal: readiness is the count reaching 0, with the
    // event recorded after it. race_delay_max_us: random delay between the
    // count-down and the event record.
    bool legacy_signal = false;
    int64_t race_delay_max_us = 0;
    NativeDDP(NcclComm* c, c10::cuda::CUDAStream s) : c(c), comm_stream(s) {}

    // Hooked parameter i has its gradient for this step.
    // grad_view (DDP's gradient_as_bucket_view): a new gradient tensor is copied
    // into the parameter's bucket slice on the stream that produced it, and
    // .grad is pointed at the slice. With in-place zeroing, later backward passes
    // accumulate straight into it. reduce_bucket is then one in-place all-reduce
    // with no copies on the comm stream. Copies there would wait for SMs behind
    // compute kernels in a CUDA graph and delay every later all-reduce.
    void grad_ready(size_t i) {
        if (grad_view) {
            at::Tensor& g = hooked_params[i].mutable_grad();
            const at::Tensor& v = hooked_view[i];
            if (g.defined() && g.data_ptr() != v.data_ptr()) {   // a new tensor (set_to_none)
                v.copy_(g);
                g = v;
            }
        }
        const size_t b = hooked_bucket[i];
        if (pending[b].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (race_delay_max_us > 0) race_delay();
            ready[b].record(c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(c->device)));
            ready_time[b].store(now_seconds(), std::memory_order_relaxed);
            ready_cpu[b].store(sched_getcpu(), std::memory_order_relaxed);
            ready_step[b].store(step, std::memory_order_release);
        }
    }

    void race_delay() const {
        thread_local std::minstd_rand engine(
            static_cast<unsigned>(std::hash<std::thread::id>{}(std::this_thread::get_id())));
        const auto microseconds = static_cast<int64_t>(engine() % static_cast<uint64_t>(race_delay_max_us + 1));
        std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    }
};

// post-hook on a parameter's AccumulateGrad node (runs on the autograd
// thread right after the gradient is accumulated, in that node's stream)
struct ReadyHook : torch::autograd::FunctionPostHook {
    NativeDDP* d;
    size_t i;     // index into d->hooked_params
    ReadyHook(NativeDDP* d, size_t i) : d(d), i(i) {}
    torch::autograd::variable_list operator()(const torch::autograd::variable_list& outputs,
                                              const torch::autograd::variable_list&) override {
        d->grad_ready(i);
        return outputs;
    }
};

NcclComm* as_comm(bridge_nccl_comm_t h) {
    if (!h.impl) native_fail("nccl comm", "null handle");
    return static_cast<NcclComm*>(h.impl);
}

NativeDDP* as_ddp(bridge_native_ddp_t h) {
    if (!h.impl) native_fail("native ddp", "null handle");
    return static_cast<NativeDDP*>(h.impl);
}

ncclDataType_t nccl_type(at::ScalarType t) {
    switch (t) {
        case at::kFloat:    return ncclFloat32;
        case at::kDouble:   return ncclFloat64;
        case at::kHalf:     return ncclFloat16;
        case at::kBFloat16: return ncclBfloat16;
        case at::kLong:     return ncclInt64;
        case at::kInt:      return ncclInt32;
        case at::kChar:     return ncclInt8;
        case at::kByte:
        case at::kBool:     return ncclUint8;
        default: native_fail("nccl_type", "unsupported dtype");
    }
}

// flat[offset : offset + numel] laid out like t (t's strides when t is dense,
// e.g. channels-last conv weights), so gradient <-> bucket copies are straight
// element copies (the multi-tensor fast path) rather than transposes. Made with
// set_ on the bucket's storage rather than as a view: with grad_view these
// become the parameters' .grad, and libtorch's Optimizer::zero_grad calls
// detach_() on gradients, which autograd views refuse.
at::Tensor view_like(const at::Tensor& flat, int64_t offset, const at::Tensor& t) {
    auto out = at::empty({0}, flat.options());
    if (t.is_non_overlapping_and_dense())
        out.set_(flat.storage(), flat.storage_offset() + offset, t.sizes(), t.strides());
    else
        out.set_(flat.storage(), flat.storage_offset() + offset, t.sizes());
    return out;
}

} // namespace

extern "C" {

int32_t bridge_nccl_unique_id(uint8_t* out) {
    NAT_TRY
    ncclUniqueId id;
    NCCL_OK(ncclGetUniqueId(&id));
    std::memcpy(out, id.internal, NCCL_UNIQUE_ID_BYTES);
    return NCCL_UNIQUE_ID_BYTES;
    NAT_CATCH
}

bridge_nccl_comm_t bridge_nccl_comm_init(const uint8_t* id, int32_t world_size, int32_t rank,
                                         int32_t device) {
    NAT_TRY
    chai_dist_bind_thread_to(device);     // cudaSetDevice + CPU affinity (see dist.cpp)
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device));
    ncclUniqueId uid;
    std::memcpy(uid.internal, id, NCCL_UNIQUE_ID_BYTES);
    auto* c = new NcclComm();
    c->rank = rank;
    c->world = world_size;
    c->device = device;
    NCCL_OK(ncclCommInitRank(&c->comm, world_size, uid, rank));
    c->scalar = at::zeros({1}, at::TensorOptions().dtype(at::kDouble).device(at::kCUDA, device));
    return bridge_nccl_comm_t{c};
    NAT_CATCH
}

void bridge_nccl_comm_free(bridge_nccl_comm_t h) {
    auto* c = static_cast<NcclComm*>(h.impl);
    if (!c) return;
    try {
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(c->device));
        c10::cuda::device_synchronize();
    } catch (...) {}
    // nothing is in flight after the synchronize; abort tears down locally
    // without waiting on the other ranks
    if (c->comm) (void)ncclCommAbort(c->comm);
    delete c;
}

double bridge_nccl_allreduce_scalar(bridge_nccl_comm_t h, double value, int32_t op) {
    NAT_TRY
    auto* c = as_comm(h);
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(c->device));
    auto stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(c->device));
    c->scalar.fill_(value);
    const ncclRedOp_t rop = op == 1 ? ncclMax : op == 2 ? ncclMin : ncclSum;
    NCCL_OK(ncclAllReduce(c->scalar.data_ptr(), c->scalar.data_ptr(), 1, ncclFloat64, rop,
                          c->comm, stream.stream()));
    return c->scalar.item<double>();          // waits for the stream
    NAT_CATCH
}

// Broadcast every tensor from `root`, in place, as one NCCL group on the
// current stream (what the forward pass will read next).
void bridge_nccl_broadcast(bridge_nccl_comm_t h, const bridge_tensor_t* ts, int64_t n, int32_t root) {
    NAT_TRY
    auto* c = as_comm(h);
    if (n == 0) return;
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(c->device));
    auto stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(c->device)).stream();
    std::vector<at::Tensor> v;
    v.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        const at::Tensor& t = bridge_to_torch(ts[i]);
        if (!t.is_cuda() || t.get_device() != c->device)
            native_fail(__func__, "tensor is not on this rank's GPU");
        if (!t.is_non_overlapping_and_dense())
            native_fail(__func__, "tensor is not dense");
        v.push_back(t);
    }
    NCCL_OK(ncclGroupStart());
    for (auto& t : v)
        NCCL_OK(ncclBroadcast(t.data_ptr(), t.data_ptr(), static_cast<size_t>(t.numel()),
                              nccl_type(t.scalar_type()), root, c->comm, stream));
    NCCL_OK(ncclGroupEnd());
    NAT_CATCH
}

int64_t bridge_tensor_numel(bridge_tensor_t t) {
    NAT_TRY
    return bridge_to_torch(t).numel();
    NAT_CATCH
}

bridge_native_ddp_t bridge_native_ddp_create(bridge_nccl_comm_t h, const bridge_tensor_t* params,
                                             int64_t n_params, const int64_t* bucket_of,
                                             int64_t n_buckets, bool_t overlap,
                                             bool_t capture_ready, bool_t grad_view,
                                             bool_t high_priority) {
    NAT_TRY
    auto* c = as_comm(h);
    const auto dev = static_cast<c10::DeviceIndex>(c->device);
    c10::cuda::CUDAGuard g(dev);
    // c10d's NCCL stream is a normal-priority pool stream; high_priority lets
    // the bucket all-reduces take SMs ahead of the compute kernels
    auto* d = new NativeDDP(c, c10::cuda::getStreamFromPool(high_priority != 0, dev));
    d->buckets.resize(static_cast<size_t>(n_buckets));
    for (int64_t i = 0; i < n_params; ++i) {
        const int64_t b = bucket_of[i];
        if (b < 0 || b >= n_buckets) native_fail(__func__, "bucket index out of range");
        const at::Tensor& p = bridge_to_torch(params[i]);
        if (!p.is_cuda() || p.get_device() != c->device)
            native_fail(__func__, "parameter is not on this rank's GPU");
        if (p.scalar_type() != at::kFloat) native_fail(__func__, "float32 parameters only");
        d->buckets[static_cast<size_t>(b)].params.push_back(p);
    }
    for (auto& bk : d->buckets) {
        if (bk.params.empty()) native_fail(__func__, "empty bucket");
        int64_t total = 0;
        for (auto& p : bk.params) total += p.numel();
        bk.flat = at::empty({total}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev));
        int64_t off = 0;
        for (auto& p : bk.params) {
            bk.views.push_back(view_like(bk.flat, off, p));
            off += p.numel();
        }
    }
    d->overlap = overlap != 0;
    if (grad_view && !d->overlap) native_fail(__func__, "grad_view needs overlap (the hooks)");
    d->grad_view = grad_view != 0;
    if (d->overlap) {
        d->pending.reset(new std::atomic<int64_t>[static_cast<size_t>(n_buckets)]);
        for (int64_t b = 0; b < n_buckets; ++b) d->pending[b].store(0);
        d->ready.resize(static_cast<size_t>(n_buckets));
        d->ready_step.reset(new std::atomic<int64_t>[static_cast<size_t>(n_buckets)]);
        d->ready_time.reset(new std::atomic<double>[static_cast<size_t>(n_buckets)]);
        d->issue_time.reset(new std::atomic<double>[static_cast<size_t>(n_buckets)]);
        d->ready_cpu.reset(new std::atomic<int32_t>[static_cast<size_t>(n_buckets)]);
        for (int64_t b = 0; b < n_buckets; ++b) {
            d->ready_step[b].store(-1);
            d->ready_cpu[b].store(-1);
            d->ready_time[b].store(0.0);
            d->issue_time[b].store(0.0);
        }
        for (size_t b = 0; b < d->buckets.size(); ++b)
            for (size_t k = 0; k < d->buckets[b].params.size(); ++k) {
                auto& p = d->buckets[b].params[k];
                if (!p.requires_grad() || !p.is_leaf())
                    native_fail(__func__, "parameter is not a leaf that requires grad");
                d->hooked_params.push_back(p);
                d->hooked_bucket.push_back(b);
                d->hooked_view.push_back(d->buckets[b].views[k]);
            }
        d->hooked_acc.resize(d->hooked_params.size());
        d->hook_key.assign(d->hooked_params.size(), 0);
    }
    if (capture_ready) {
        // CUDA graphs: build the accumulators on a side stream that has waited
        // for the caller's stream (s.wait_stream(current)) and keep them alive,
        // as PyTorch's DDP recipe does. Eager forwards create accumulators on the
        // stream current at the time. One made by an eager warmup step on the
        // legacy default stream and kept alive into the capture (the previous
        // loss holds its graph) would make capture fail ("operation would make
        // the legacy stream depend on a capturing blocking stream").
        auto caller = c10::cuda::getCurrentCUDAStream(dev);
        auto side = c10::cuda::getStreamFromPool(false, dev);
        at::cuda::CUDAEvent ev;
        ev.record(caller);
        ev.block(side);
        c10::cuda::CUDAStreamGuard sg(side);
        for (auto& bk : d->buckets)
            for (auto& p : bk.params)
                if (p.requires_grad() && p.is_leaf())
                    d->pinned_acc.push_back(torch::autograd::impl::grad_accumulator(p));
        // overlap: hooked_params is in the same order. Hook each one here, so
        // arm() finds them already hooked.
        if (d->overlap)
            for (size_t i = 0; i < d->hooked_params.size(); ++i) {
                auto& acc = d->pinned_acc.at(i);
                d->hook_key[i] = acc->add_post_hook(std::make_unique<ReadyHook>(d, i));
                d->hooked_acc[i] = acc;
            }
    }
    return bridge_native_ddp_t{d};
    NAT_CATCH
}

void bridge_native_ddp_arm(bridge_native_ddp_t h) {
    NAT_TRY
    auto* d = as_ddp(h);
    if (!d->overlap) return;
    d->step += 1;
    for (size_t b = 0; b < d->buckets.size(); ++b)
        d->pending[b].store(static_cast<int64_t>(d->buckets[b].params.size()), std::memory_order_release);
    for (size_t i = 0; i < d->hooked_params.size(); ++i) {
        // the accumulator of this step's graph; none if the forward did not use the parameter
        auto acc = torch::autograd::impl::try_get_grad_accumulator(d->hooked_params[i]);
        if (!acc || d->hooked_acc[i].lock() == acc) continue;     // unused, or already hooked
        d->hook_key[i] = acc->add_post_hook(std::make_unique<ReadyHook>(d, i));
        d->hooked_acc[i] = acc;
    }
    NAT_CATCH
}

void bridge_native_ddp_grads_ready(bridge_native_ddp_t h) {
    NAT_TRY
    auto* d = as_ddp(h);
    const auto dev = static_cast<c10::DeviceIndex>(d->c->device);
    c10::cuda::CUDAGuard g(dev);
    d->grads_ready.record(c10::cuda::getCurrentCUDAStream(dev));
    d->grads_ready.block(d->comm_stream);
    NAT_CATCH
}

void bridge_native_ddp_reduce_bucket(bridge_native_ddp_t h, int64_t b) {
    NAT_TRY
    auto* d = as_ddp(h);
    auto* c = d->c;
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(c->device));
    c10::cuda::CUDAStreamGuard sg(d->comm_stream);
    at::NoGradGuard ng;
    auto& bk = d->buckets.at(static_cast<size_t>(b));
    if (d->overlap) {
        if (d->pending[b].load(std::memory_order_acquire) != 0)
            native_fail(__func__, "bucket incomplete after backward (unused parameter, or arm() not called)");
        d->issue_time[b].store(now_seconds(), std::memory_order_relaxed);
        d->ready[b].block(d->comm_stream);
    }
    if (d->grad_view) {      // every gradient of the bucket is its slice (the hooks ran)
        NCCL_OK(ncclAllReduce(bk.flat.data_ptr(), bk.flat.data_ptr(), static_cast<size_t>(bk.flat.numel()),
                              ncclFloat32, ncclAvg, c->comm, d->comm_stream.stream()));
        return;
    }
    std::vector<at::Tensor> grads;
    grads.reserve(bk.params.size());
    for (auto& p : bk.params) {
        const at::Tensor& gr = p.grad();
        if (!gr.defined()) native_fail(__func__, "a parameter has no gradient (unused parameter?)");
        grads.push_back(gr);
    }
    at::_foreach_copy_(bk.views, grads);
    NCCL_OK(ncclAllReduce(bk.flat.data_ptr(), bk.flat.data_ptr(), static_cast<size_t>(bk.flat.numel()),
                          ncclFloat32, ncclAvg, c->comm, d->comm_stream.stream()));
    at::_foreach_copy_(grads, bk.views);
    NAT_CATCH
}

void bridge_native_ddp_finish(bridge_native_ddp_t h) {
    NAT_TRY
    auto* d = as_ddp(h);
    const auto dev = static_cast<c10::DeviceIndex>(d->c->device);
    c10::cuda::CUDAGuard g(dev);
    d->comm_done.record(d->comm_stream);
    d->comm_done.block(c10::cuda::getCurrentCUDAStream(dev));
    NAT_CATCH
}

void bridge_native_ddp_free(bridge_native_ddp_t h) {
    auto* d = static_cast<NativeDDP*>(h.impl);
    if (!d) return;
    try {
        c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(d->c->device));
        d->comm_stream.synchronize();
        for (size_t i = 0; i < d->hooked_acc.size(); ++i)
            if (auto acc = d->hooked_acc[i].lock()) acc->del_post_hook(d->hook_key[i]);
    } catch (...) {}
    delete d;
}

} // extern "C"

// Issuer: a thread other than the one running backward polls bucket readiness
// and calls reduce_bucket itself.

int32_t bridge_native_ddp_bucket_ready(bridge_native_ddp_t h, int64_t b) {
    NAT_TRY
    auto* d = as_ddp(h);
    if (!d->overlap) native_fail(__func__, "needs overlap (the hooks)");
    if (b < 0 || b >= static_cast<int64_t>(d->buckets.size())) native_fail(__func__, "bucket index out of range");
    if (d->legacy_signal) return d->pending[b].load(std::memory_order_acquire) == 0 ? 1 : 0;
    return d->ready_step[b].load(std::memory_order_acquire) == d->step ? 1 : 0;
    NAT_CATCH
}

void bridge_native_ddp_bucket_times(bridge_native_ddp_t h, int64_t b, double* ready_time, double* issue_time,
                                    int32_t* ready_cpu) {
    NAT_TRY
    auto* d = as_ddp(h);
    if (!d->overlap) native_fail(__func__, "needs overlap (the hooks)");
    *ready_time = d->ready_time[b].load(std::memory_order_relaxed);
    *issue_time = d->issue_time[b].load(std::memory_order_relaxed);
    *ready_cpu = d->ready_cpu[b].load(std::memory_order_relaxed);
    NAT_CATCH
}

void bridge_native_ddp_set_race_test(bridge_native_ddp_t h, bool_t legacy_signal, int64_t delay_max_us) {
    NAT_TRY
    auto* d = as_ddp(h);
    d->legacy_signal = legacy_signal != 0;
    d->race_delay_max_us = delay_max_us > 0 ? delay_max_us : 0;
    NAT_CATCH
}

namespace {
struct BackwardThread {
    std::thread thread;
    std::atomic<int32_t> done{0};
    std::exception_ptr error;
    double end_time = 0.0;
    int32_t start_cpu = -1, end_cpu = -1;
};
}

double bridge_now_seconds(void) { return now_seconds(); }

bridge_backward_thread_t bridge_backward_start(bridge_tensor_t loss, int32_t device) {
    NAT_TRY
    auto* t = new BackwardThread();
    at::Tensor loss_tensor = bridge_to_torch(loss);
    t->thread = std::thread([t, loss_tensor, device]() mutable {
        try {
            // the startup core set and the rank's device, as for rank threads
            chai_dist_bind_thread_to(device);
            t->start_cpu = sched_getcpu();
            loss_tensor.backward();
        } catch (...) {
            t->error = std::current_exception();
        }
        t->end_cpu = sched_getcpu();
        t->end_time = now_seconds();
        t->done.store(1, std::memory_order_release);
    });
    return bridge_backward_thread_t{t};
    NAT_CATCH
}

int32_t bridge_backward_done(bridge_backward_thread_t h) {
    auto* t = static_cast<BackwardThread*>(h.impl);
    if (!t) native_fail(__func__, "null handle");
    return t->done.load(std::memory_order_acquire);
}

double bridge_backward_join(bridge_backward_thread_t h, int32_t* start_cpu, int32_t* end_cpu) {
    auto* t = static_cast<BackwardThread*>(h.impl);
    if (!t) native_fail(__func__, "null handle");
    if (t->thread.joinable()) t->thread.join();
    if (t->error) {
        try {
            std::rethrow_exception(t->error);
        } catch (const std::exception& e) {
            native_fail(__func__, e.what());
        } catch (...) {
            native_fail(__func__, "unknown exception in backward");
        }
    }
    const double end_time = t->end_time;
    *start_cpu = t->start_cpu;
    *end_cpu = t->end_cpu;
    delete t;
    return end_time;
}

int32_t bridge_current_cpu(void) { return sched_getcpu(); }

void bridge_os_yield(void) { std::this_thread::yield(); }
