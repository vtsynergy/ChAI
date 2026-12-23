// Distributed data-parallel training for ChAI (CUDA builds).
//
// ChAI drives PyTorch's own C++ DDP engine through the bridge (bridge/lib/dist.cpp):
// an NCCL process group and c10d::Reducer, which buckets gradients and starts
// their all-reduce from autograd hooks while the backward pass is still running.
// DistributedDataParallel below mirrors torch.nn.parallel.DistributedDataParallel
// with its defaults (25 MB buckets, 1 MB first bucket, buffers broadcast from
// rank 0 before each forward).
//
// One rank per GPU. Within a node the ranks are Chapel tasks of one process:
//
//   var store = new DistStore();                     // in-process rendezvous
//   coforall r in 0..<nGPUs {
//     var pg = new ProcessGroup(store.borrow(), r, nGPUs, device=r);
//     var model = ...;                               // build on this task's GPU
//     var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
//     var ddp = new DistributedDataParallel(pg.borrow(), params, bufs);
//     var opt = new FusedAdam(params, lr=1e-3);
//     for step {
//       opt.zeroGrad();
//       ddp.preForward(); var out = model.forward(x, B); ddp.postForward();
//       var loss = crossEntropyLoss(out, y); loss.backward();   // all-reduce overlaps
//       opt.step();
//     }
//   }
//
// Across nodes, each process creates a TCP store (rank-0 host and port) instead.
// NativeDDP is the Chapel-native engine over raw NCCL (bridge/lib/dist_native.cpp).
module BridgeDist {
    use Bridge;
    use CTypes;
    use List;
    use Reflection;

    extern record bridge_dist_store_t { var impl: c_ptr(void); }
    extern record bridge_dist_pg_t    { var impl: c_ptr(void); }
    extern record bridge_ddp_t        { var impl: c_ptr(void); }

    extern "bridge_dist_store_hash" proc bridgeDistStoreHash(): bridge_dist_store_t;
    extern "bridge_dist_store_tcp" proc bridgeDistStoreTcp(host: c_ptrConst(c_char), in port: int(32),
        in worldSize: int(32), in isServer: bool, in timeoutS: int(32)): bridge_dist_store_t;
    extern "bridge_dist_store_free" proc bridgeDistStoreFree(in s: bridge_dist_store_t): void;
    extern "bridge_dist_library_versions" proc bridgeDistLibraryVersions(versionText: c_ptr(c_char), in capacity: int(32)): void;
    extern "bridge_dist_runtime_settings" proc bridgeDistRuntimeSettings(settingsText: c_ptr(c_char), in capacity: int(32)): void;

    // "nccl=<x.y.z>;cudnn=<n>;cudart=<n>" for the libtorch this process runs
    proc distLibraryVersions(): string {
        var buffer: [0..<256] c_char;
        bridgeDistLibraryVersions(c_ptrTo(buffer[0]), 256);
        return try! string.createCopyingBuffer(c_ptrTo(buffer[0]): c_ptrConst(c_char));
    }

    // "tf32_matmul=<0|1>;tf32_cudnn=<0|1>;libtorch_threads=<n>", read from libtorch when called
    proc distRuntimeSettings(): string {
        var buffer: [0..<256] c_char;
        bridgeDistRuntimeSettings(c_ptrTo(buffer[0]), 256);
        return try! string.createCopyingBuffer(c_ptrTo(buffer[0]): c_ptrConst(c_char));
    }
    extern "bridge_dist_pg_nccl" proc bridgeDistPgNccl(in s: bridge_dist_store_t, in rank: int(32),
        in worldSize: int(32), in device: int(32)): bridge_dist_pg_t;
    extern "bridge_dist_pg_free" proc bridgeDistPgFree(in p: bridge_dist_pg_t): void;
    extern "bridge_dist_bind_process_device" proc bridgeDistBindProcessDevice(in device: int(32)): void;
    extern proc getenv(name: c_ptrConst(c_char)): c_ptrConst(c_char);
    extern "bridge_dist_barrier" proc bridgeDistBarrier(in p: bridge_dist_pg_t): void;
    extern "bridge_dist_allreduce_scalar" proc bridgeDistAllreduceScalar(in p: bridge_dist_pg_t,
        in v: real(64), in op: int(32)): real(64);
    extern "bridge_dist_broadcast" proc bridgeDistBroadcast(in p: bridge_dist_pg_t,
        ts: c_ptr(bridge_tensor_t), in n: int(64), in src: int(32)): void;
    extern "bridge_dist_max_divergence" proc bridgeDistMaxDivergence(in p: bridge_dist_pg_t,
        ts: c_ptr(bridge_tensor_t), in n: int(64)): real(64);
    extern "bridge_tensors_copy_" proc bridgeTensorsCopy(dst: c_ptr(bridge_tensor_t),
        src: c_ptr(bridge_tensor_t), in n: int(64)): void;
    extern "bridge_ddp_create" proc bridgeDdpCreate(in p: bridge_dist_pg_t,
        params: c_ptr(bridge_tensor_t), in nParams: int(64),
        buffers: c_ptr(bridge_tensor_t), in nBuffers: int(64),
        in bucketCapMB: real(64), in broadcastBuffers: bool,
        in gradientAsBucketView: bool, in captureReady: bool): bridge_ddp_t;
    extern "bridge_ddp_pre_forward" proc bridgeDdpPreForward(in d: bridge_ddp_t): void;
    extern "bridge_ddp_post_forward" proc bridgeDdpPostForward(in d: bridge_ddp_t): void;
    extern "bridge_ddp_free" proc bridgeDdpFree(in d: bridge_ddp_t): void;
    extern "bridge_ddp_num_buckets" proc bridgeDdpNumBuckets(in d: bridge_ddp_t): int(64);

    // pointer to the first element, nil for an empty array
    proc tensorsPtr(ref a: [] bridge_tensor_t): c_ptr(bridge_tensor_t) {
        if a.size == 0 then return nil;
        return c_ptrTo(a[a.domain.low]);
    }

    // Rendezvous store. new DistStore() is in-process (ranks are tasks of this
    // process); the TCP form connects processes (rank 0's host is the server).
    class DistStore {
        var h: bridge_dist_store_t;
        proc init() {
            this.h = bridgeDistStoreHash();
        }
        proc init(host: string, port: int, worldSize: int, isServer: bool, timeoutS: int = 600) {
            this.h = bridgeDistStoreTcp(host.c_str(), port: int(32), worldSize: int(32),
                                        isServer, timeoutS: int(32));
        }
        proc deinit() {
            if h.impl != nil then bridgeDistStoreFree(h);
        }
    }

    // NCCL process group for one rank. Creating it binds the calling task's
    // thread to `device` (cudaSetDevice + ChAI's per-task default device).
    class ProcessGroup {
        var h: bridge_dist_pg_t;
        const rank: int;
        const worldSize: int;
        const device: int;

        proc init(store: borrowed DistStore, rank: int, worldSize: int, device: int) {
            this.h = bridgeDistPgNccl(store.h, rank: int(32), worldSize: int(32), device: int(32));
            this.rank = rank;
            this.worldSize = worldSize;
            this.device = device;
        }
        proc deinit() {
            if h.impl != nil then bridgeDistPgFree(h);
        }
        proc barrier() do bridgeDistBarrier(h);
        proc allReduceSum(x: real): real do return bridgeDistAllreduceScalar(h, x, 0);
        proc allReduceMax(x: real): real do return bridgeDistAllreduceScalar(h, x, 1);
        proc allReduceMin(x: real): real do return bridgeDistAllreduceScalar(h, x, 2);
        proc broadcast(ref ts: [] bridge_tensor_t, src: int = 0) do
            bridgeDistBroadcast(h, tensorsPtr(ts), ts.size, src: int(32));
        // max over ranks of |t - t on rank 0| (0 when replicas are identical)
        proc maxDivergence(ref ts: [] bridge_tensor_t): real do
            return bridgeDistMaxDivergence(h, tensorsPtr(ts), ts.size);
    }

    // torch.nn.parallel.DistributedDataParallel for a ChAI model's parameter and
    // buffer handles. Construction checks shapes across ranks and broadcasts
    // rank 0's parameters and buffers. Call preForward()/postForward() around
    // the model's forward; backward() then all-reduces (averages) gradients.
    // bucketCapMB <= 0 means DDP's default (25 MB, first bucket 1 MB).
    class DistributedDataParallel {
        var h: bridge_ddp_t;
        var pg: borrowed ProcessGroup;

        // captureReady: the training step will be captured as a CUDA graph, so
        // build the engine on a side stream (PyTorch's DDP + CUDA graphs recipe).
        proc init(pg: borrowed ProcessGroup, ref params: [] bridge_tensor_t,
                  ref buffers: [] bridge_tensor_t, bucketCapMB: real = 0.0,
                  broadcastBuffers: bool = true, gradientAsBucketView: bool = false,
                  captureReady: bool = false) {
            this.h = bridgeDdpCreate(pg.h, tensorsPtr(params), params.size,
                                     tensorsPtr(buffers), buffers.size,
                                     bucketCapMB, broadcastBuffers, gradientAsBucketView,
                                     captureReady);
            this.pg = pg;
        }
        proc deinit() {
            if h.impl != nil then bridgeDdpFree(h);
        }
        proc preForward() do bridgeDdpPreForward(h);
        proc postForward() do bridgeDdpPostForward(h);
        // the Reducer's autograd hooks reduce the gradients during backward
        proc backward(const ref loss) do loss.backward();
        proc numBuckets(): int do return bridgeDdpNumBuckets(h);
    }

    // Chapel-native engine, without c10d. The bridge (bridge/lib/dist_native.cpp)
    // exposes NCCL (the copy inside libtorch) and per-bucket flatten, all-reduce
    // and unflatten on a communication stream. Everything else below is the engine.
    extern record bridge_nccl_comm_t  { var impl: c_ptr(void); }
    extern record bridge_native_ddp_t { var impl: c_ptr(void); }
    extern "bridge_dist_store_set" proc bridgeDistStoreSet(in s: bridge_dist_store_t,
        key: c_ptrConst(c_char), value: c_ptr(uint(8)), in n: int(64)): void;
    extern "bridge_dist_store_get" proc bridgeDistStoreGet(in s: bridge_dist_store_t,
        key: c_ptrConst(c_char), value: c_ptr(uint(8)), in n: int(64)): void;
    extern "bridge_nccl_unique_id" proc bridgeNcclUniqueId(id: c_ptr(uint(8))): int(32);
    extern "bridge_nccl_comm_init" proc bridgeNcclCommInit(id: c_ptr(uint(8)), in worldSize: int(32),
        in rank: int(32), in device: int(32)): bridge_nccl_comm_t;
    extern "bridge_nccl_comm_free" proc bridgeNcclCommFree(in c: bridge_nccl_comm_t): void;
    extern "bridge_nccl_allreduce_scalar" proc bridgeNcclAllreduceScalar(in c: bridge_nccl_comm_t,
        in v: real(64), in op: int(32)): real(64);
    extern "bridge_nccl_broadcast" proc bridgeNcclBroadcast(in c: bridge_nccl_comm_t,
        ts: c_ptr(bridge_tensor_t), in n: int(64), in root: int(32)): void;
    extern "bridge_tensor_numel" proc bridgeTensorNumel(in t: bridge_tensor_t): int(64);
    extern "bridge_native_ddp_create" proc bridgeNativeDdpCreate(in c: bridge_nccl_comm_t,
        params: c_ptr(bridge_tensor_t), in nParams: int(64), bucketOf: c_ptr(int(64)),
        in nBuckets: int(64), in overlap: bool, in captureReady: bool, in gradView: bool,
        in highPriority: bool): bridge_native_ddp_t;
    extern "bridge_native_ddp_arm" proc bridgeNativeDdpArm(in d: bridge_native_ddp_t): void;
    extern "bridge_native_ddp_grads_ready" proc bridgeNativeDdpGradsReady(in d: bridge_native_ddp_t): void;
    extern "bridge_native_ddp_reduce_bucket" proc bridgeNativeDdpReduceBucket(in d: bridge_native_ddp_t,
        in b: int(64)): void;
    extern "bridge_native_ddp_finish" proc bridgeNativeDdpFinish(in d: bridge_native_ddp_t): void;
    extern "bridge_native_ddp_free" proc bridgeNativeDdpFree(in d: bridge_native_ddp_t): void;
    // Issuer: the rank's task polls bucket readiness while backward runs on a
    // dedicated C++ thread.
    extern record bridge_backward_thread_t { var impl: c_ptr(void); }
    extern "bridge_native_ddp_bucket_ready" proc bridgeNativeDdpBucketReady(in d: bridge_native_ddp_t,
        in b: int(64)): int(32);
    extern "bridge_native_ddp_bucket_times" proc bridgeNativeDdpBucketTimes(in d: bridge_native_ddp_t,
        in b: int(64), readyTime: c_ptr(real(64)), issueTime: c_ptr(real(64)), readyCpu: c_ptr(int(32))): void;
    extern "bridge_native_ddp_set_race_test" proc bridgeNativeDdpSetRaceTest(in d: bridge_native_ddp_t,
        in legacySignal: bool, in delayMaxMicroseconds: int(64)): void;
    extern "bridge_backward_start" proc bridgeBackwardStart(in loss: bridge_tensor_t,
        in device: int(32)): bridge_backward_thread_t;
    extern "bridge_backward_done" proc bridgeBackwardDone(in t: bridge_backward_thread_t): int(32);
    extern "bridge_backward_join" proc bridgeBackwardJoin(in t: bridge_backward_thread_t,
        startCpu: c_ptr(int(32)), endCpu: c_ptr(int(32))): real(64);
    extern "bridge_now_seconds" proc bridgeNowSeconds(): real(64);
    extern "bridge_os_yield" proc bridgeOsYield(): void;
    extern "bridge_current_cpu" proc bridgeCurrentCpu(): int(32);

    // One rank's NCCL communicator. Rank 0 creates the 128-byte NCCL id and
    // publishes it in the store (in-process or TCP, the same rendezvous as the
    // c10d path); the other ranks read it and all join. Creating it binds the
    // calling task's thread to `device`. Same collective helpers as ProcessGroup.
    class NcclComm {
        var h: bridge_nccl_comm_t;
        const rank: int;
        const worldSize: int;
        const device: int;

        proc init(store: borrowed DistStore, rank: int, worldSize: int, device: int,
                  key: string = "chai/nccl_id") {
            var id: c_array(uint(8), 128);
            if rank == 0 {
                const n = bridgeNcclUniqueId(c_ptrTo(id[0]));
                bridgeDistStoreSet(store.h, key.c_str(), c_ptrTo(id[0]), n);
            } else {
                bridgeDistStoreGet(store.h, key.c_str(), c_ptrTo(id[0]), 128);
            }
            this.h = bridgeNcclCommInit(c_ptrTo(id[0]), worldSize: int(32), rank: int(32),
                                        device: int(32));
            this.rank = rank;
            this.worldSize = worldSize;
            this.device = device;
        }
        // The 128-byte id comes from rank 0 and is moved by Chapel (no store). It is
        // a tuple, so it is a plain value wherever the rank runs (never a device
        // array on a GPU sublocale).
        proc init(ncclId: 128*uint(8), rank: int, worldSize: int, device: int) {
            var id = ncclId;
            this.h = bridgeNcclCommInit(c_ptrTo(id[0]), worldSize: int(32), rank: int(32),
                                        device: int(32));
            this.rank = rank;
            this.worldSize = worldSize;
            this.device = device;
        }
        proc deinit() {
            if h.impl != nil then bridgeNcclCommFree(h);
        }
        proc barrier() do bridgeNcclAllreduceScalar(h, 0.0, 0);
        proc allReduceSum(x: real): real do return bridgeNcclAllreduceScalar(h, x, 0);
        proc allReduceMax(x: real): real do return bridgeNcclAllreduceScalar(h, x, 1);
        proc allReduceMin(x: real): real do return bridgeNcclAllreduceScalar(h, x, 2);
        proc broadcast(ref ts: [] bridge_tensor_t, src: int = 0) do
            bridgeNcclBroadcast(h, tensorsPtr(ts), ts.size, src: int(32));
    }

    // Gradient buckets as DDP forms them: walk the parameters in reverse
    // registration order (the backward pass produces gradients roughly last
    // layer first) and close a bucket once it holds `cap` bytes. The first
    // bucket is small (1 MB) so communication can start early. bucketCapMB > 0
    // sets every cap. Fills bucketOf[0..#params.size] (bucket of each
    // parameter) and returns the number of buckets.
    // Tapered tail (tailMB > 0, native engine only): the last tailMB of
    // gradients the backward pass produces (the first parameters) go into
    // buckets of at most tailCapMB. With 25 MB buckets the last full bucket is
    // ready only shortly before the backward pass ends, so its whole all-reduce
    // is exposed. Smaller buckets there let most of it run while the first
    // layers' backward still computes.
    proc assignBuckets(ref params: [] bridge_tensor_t, ref bucketOf: [] int(64),
                       bucketCapMB: real, firstBucketMB: real = 1.0,
                       tailMB: real = 0.0, tailCapMB: real = 5.0): int {
        const MB = 1024.0 * 1024.0;
        const cap = (if bucketCapMB > 0.0 then bucketCapMB else 25.0) * MB;
        const first = if bucketCapMB > 0.0 then cap else firstBucketMB * MB;
        const lo = params.domain.low;
        var total = 0.0;
        for i in 0..#params.size do total += bridgeTensorNumel(params[lo + i]) * 4.0;
        var b = 0, fill = 0.0, seen = 0.0;
        for i in 0..#params.size by -1 {
            bucketOf[i] = b;
            const sz = bridgeTensorNumel(params[lo + i]) * 4.0;  // float32
            fill += sz; seen += sz;
            const inTail = total - seen < tailMB * MB;         // what follows is the tail
            const c = if b == 0 then first else if inTail then min(cap, tailCapMB * MB) else cap;
            if fill >= c && i > 0 { b += 1; fill = 0.0; }
        }
        return if params.size == 0 then 0 else b + 1;
    }

    // Chapel-native DistributedDataParallel. Construction makes the replicas
    // equal (rank 0's parameters and buffers), preForward broadcasts the
    // buffers (BatchNorm statistics) like DDP's broadcast_buffers, and
    // backward(loss) runs the backward pass and averages the gradients bucket
    // by bucket over NCCL on the communication stream.
    // overlap (default): each bucket's all-reduce waits on the GPU only for
    // that bucket's gradients (an event its last gradient records), so early
    // buckets are reduced while the backward pass of earlier layers still
    // runs. Without overlap the reduction starts after the whole backward.
    config const NativeOverlap = true;
    // Gradients live in the bucket buffers (PyTorch DDP's gradient_as_bucket_view),
    // so the communication stream runs only the in-place all-reduces (needs
    // overlap). With false, the comm stream also copies gradients into and out of
    // the buckets. In CUDA-graph mode across nodes those copies wait behind
    // compute and delay every later all-reduce.
    config const NativeGradView = true;
    // High-priority communication stream (opt-in; c10d uses normal priority).
    config const NativeCommPriority = false;
    // tapered tail (see assignBuckets): the last NativeTailMB of gradients go in
    // buckets of at most NativeTailBucketMB; 0 = DDP's bucketing
    config const NativeTailMB = 0.0, NativeTailBucketMB = 5.0;

    class NativeDDP {
        var h: bridge_native_ddp_t;
        var comm: borrowed NcclComm;
        var nBuckets: int;
        var bufDom: domain(1);
        var bufs: [bufDom] bridge_tensor_t;
        var broadcastBuffers: bool;
        var overlap: bool;

        proc init(comm: borrowed NcclComm, ref params: [] bridge_tensor_t,
                  ref buffers: [] bridge_tensor_t, bucketCapMB: real = 0.0,
                  broadcastBuffers: bool = true, captureReady: bool = false,
                  overlap: bool = NativeOverlap, gradView: bool = NativeGradView && overlap,
                  highPriority: bool = NativeCommPriority) {
            comm.broadcast(params, 0);
            if buffers.size > 0 then comm.broadcast(buffers, 0);
            var bucketOf: [0..#max(params.size, 1)] int(64);
            const nb = assignBuckets(params, bucketOf, bucketCapMB,
                                     tailMB=NativeTailMB, tailCapMB=NativeTailBucketMB);
            this.h = bridgeNativeDdpCreate(comm.h, tensorsPtr(params), params.size,
                                           if nb > 0 then c_ptrTo(bucketOf[0]) else nil, nb, overlap,
                                           captureReady, gradView, highPriority);
            this.comm = comm;
            this.nBuckets = nb;
            this.bufDom = {0..#buffers.size};
            this.bufs = buffers;
            this.broadcastBuffers = broadcastBuffers;
            this.overlap = overlap;
        }
        proc deinit() {
            if h.impl != nil then bridgeNativeDdpFree(h);
        }
        proc preForward() {
            if broadcastBuffers && bufDom.size > 0 then comm.broadcast(bufs, 0);
        }
        proc postForward() { }
        proc backward(const ref loss) {
            bridgeNativeDdpArm(h);
            loss.backward();
            if !overlap then bridgeNativeDdpGradsReady(h);
            for b in 0..<nBuckets do bridgeNativeDdpReduceBucket(h, b);   // same order on every rank
            bridgeNativeDdpFinish(h);
        }
        proc numBuckets(): int do return nBuckets;
    }

    // The engine follows the group type: a c10d ProcessGroup gives libtorch's
    // DDP engine, an NcclComm the Chapel-native one. Same methods on both.
    proc newDDP(group: borrowed ProcessGroup, ref params: [] bridge_tensor_t,
                ref buffers: [] bridge_tensor_t, bucketCapMB: real = 0.0,
                broadcastBuffers: bool = true, captureReady: bool = false) do
        return new DistributedDataParallel(group, params, buffers, bucketCapMB=bucketCapMB,
                                           broadcastBuffers=broadcastBuffers, captureReady=captureReady);
    proc newDDP(group: borrowed NcclComm, ref params: [] bridge_tensor_t,
                ref buffers: [] bridge_tensor_t, bucketCapMB: real = 0.0,
                broadcastBuffers: bool = true, captureReady: bool = false) do
        return new NativeDDP(group, params, buffers, bucketCapMB=bucketCapMB,
                             broadcastBuffers=broadcastBuffers, captureReady=captureReady);

    // Launch. Two ways to run N ranks:
    //   threads   one process, one Chapel task per GPU, in-process store
    //             (coforall r in 0..<N, as in the example above);
    //   processes one rank per process, started by a launcher. torchrun
    //             --no-python sets RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR,
    //             MASTER_PORT; with -sslurmRanks=true, srun's SLURM_PROCID,
    //             SLURM_NTASKS and SLURM_LOCALID (then MASTER_ADDR/MASTER_PORT
    //             come from the job).
    //             Rank 0 serves a TCP store on MASTER_PORT + storePortOffset
    //             (torchrun's own store already holds MASTER_PORT).
    proc envStr(name: string, dflt: string = ""): string {
        const p = getenv(name.c_str());
        if p == nil then return dflt;
        return try! string.createCopyingBuffer(p);
    }
    proc envInt(name: string, dflt: int): int {
        const v = envStr(name);
        if v == "" then return dflt;
        return try! v: int;
    }
    record ProcLaunch {
        var rank, worldSize, localRank: int;
        var masterAddr: string;
        var masterPort: int;
    }
    // Ranks started directly by srun. Off by default: every job with several tasks
    // or nodes has SLURM_NTASKS > 1, and a one-process run in it would wait
    // forever for ranks nobody started.
    config const slurmRanks = false;
    // non-nil fields only when started by a launcher (one rank per process)
    proc procLaunch(): (bool, ProcLaunch) {
        var l: ProcLaunch;
        if envStr("RANK") != "" && envStr("WORLD_SIZE") != "" {
            l.rank = envInt("RANK", 0); l.worldSize = envInt("WORLD_SIZE", 1);
            l.localRank = envInt("LOCAL_RANK", 0);
        } else if slurmRanks && envStr("SLURM_PROCID") != "" && envInt("SLURM_NTASKS", 1) > 1 {
            l.rank = envInt("SLURM_PROCID", 0); l.worldSize = envInt("SLURM_NTASKS", 1);
            l.localRank = envInt("SLURM_LOCALID", 0);
        } else {
            return (false, l);
        }
        l.masterAddr = envStr("MASTER_ADDR", "127.0.0.1");
        l.masterPort = envInt("MASTER_PORT", 29500);
        return (true, l);
    }
    config const storePortOffset = 1;

    // Process mode: bind this process to its GPU, rendezvous over TCP, and
    // return the store (keep it alive as long as the process group).
    proc procStore(const ref l: ProcLaunch): owned DistStore {
        bridgeDistBindProcessDevice(l.localRank: int(32));
        return new DistStore(l.masterAddr, l.masterPort + storePortOffset,
                             l.worldSize, l.rank == 0);
    }

    // A model's buffers (BatchNorm running statistics), or none for models
    // that define no collectBuffers (e.g. the transformers).
    proc collectBuffersIfAny(const ref m): [] bridge_tensor_t {
        var lst = new list(bridge_tensor_t);
        if canResolveMethod(m, "collectBuffers", lst) then m.collectBuffers(lst);
        var arr: [0..#lst.size] bridge_tensor_t;
        for i in 0..#lst.size do arr[i] = lst[i];
        return arr;
    }

    // dst[i].copy_(src[i]) without autograd (e.g. a reference model's weights)
    proc copyTensors(ref dst: [] bridge_tensor_t, ref src: [] bridge_tensor_t) {
        if dst.size != src.size then halt("copyTensors: ", dst.size, " vs ", src.size, " tensors");
        bridgeTensorsCopy(tensorsPtr(dst), tensorsPtr(src), dst.size);
    }
}
