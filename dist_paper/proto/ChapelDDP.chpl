// Chapel-driven DDP prototype: data-parallel training where Chapel owns the topology, the rank numbering,
// the NCCL bootstrap, the bucket assignment, and the issue order and issue time of every all-reduce.
// libtorch runs the backward pass on a dedicated C++ thread; its gradient hooks only count down and record
// events (bridge/lib/dist_native.cpp).
module ChapelDDP {
    use Bridge;
    use BridgeDist;
    use CTypes;

    // How the issuer waits between readiness polls. "os" yields the OS thread: the Chapel task keeps its
    // worker, so nothing else runs there and the thread's CUDA device cannot change under it. "chapel"
    // yields the Chapel task to the scheduler (for comparison only).
    config const pollMode = "os";

    // One rank's place in the job, computed by Chapel from the locale and the GPU index.
    record RankPlace {
        var rank: int;
        var worldSize: int;
        var localGpu: int;
    }

    proc rankPlace(localeId: int, localGpu: int, gpusPerLocale: int): RankPlace do
        return new RankPlace(localeId * gpusPerLocale + localGpu, numLocales * gpusPerLocale, localGpu);

    // NCCL bootstrap through Chapel: the id is created where this is called (locale 0, rank 0's node) and
    // returned as a tuple, which every rank receives by value through the enclosing coforall and on clauses.
    proc createNcclId(): 128*uint(8) {
        var ncclId: 128*uint(8);
        const size = bridgeNcclUniqueId(c_ptrTo(ncclId[0]));
        if size != 128 then halt("NCCL unique id has ", size, " bytes, expected 128");
        return ncclId;
    }

    // The DDP strategy. Parameters, gradients and optimizer state are replicated, with one all-reduce
    // (average) per bucket, issued in bucket order. Bucket 0 holds the last parameters, which backward
    // produces first (assignBuckets). A ZeRO or FSDP-style strategy would replace issueOrder, the collective
    // per bucket and the optimizer step; this record is the DDP instance of that interface.
    record DDPStrategy {
        var bucketCapMB: real = 25.0;
        proc issueOrder(bucketCount: int) do return 0..<bucketCount;
    }

    // What one overlapped backward did, for the diagnostics (host times, milliseconds). The CPU fields
    // record where each thread ran: a polling thread that shares a core with the thread woken at backward's
    // end can delay the return, so the cores of every thread involved are logged every step.
    record IssueReport {
        var buckets: int;
        var issuedBeforeBackwardEnd: int;
        var largestIssueLagMilliseconds: real;
        var backwardMilliseconds: real;
        // from backward's end on its thread to the issuer running again after the join
        var joinReturnMilliseconds: real;
        var issuerCpuBefore: int = -1;
        var issuerCpuAfter: int = -1;
        var backwardCpuStart: int = -1;
        var backwardCpuEnd: int = -1;
        var hookCpuLowest: int = -1;
        var hookCpuHighest: int = -1;
        // buckets whose publishing hook ran on the issuer's core
        var hooksOnIssuerCpu: int;
    }

    // The issuer's loop: waits for each bucket in the strategy's issue order and enqueues its all-reduce.
    proc issueBuckets(ddp: borrowed NativeDDP, backwardThread: bridge_backward_thread_t,
                      const ref strategy: DDPStrategy) {
        for bucket in strategy.issueOrder(ddp.numBuckets()) {
            while bridgeNativeDdpBucketReady(ddp.h, bucket) == 0 {
                // readiness is published before backward finishes, so a finished backward with the bucket
                // still not ready means a parameter without a gradient this step
                if bridgeBackwardDone(backwardThread) == 1 && bridgeNativeDdpBucketReady(ddp.h, bucket) == 0 then
                    halt("bucket ", bucket, " never became ready (a parameter got no gradient)");
                if pollMode == "chapel" then currentTask.yieldExecution(); else bridgeOsYield();
            }
            bridgeNativeDdpReduceBucket(ddp.h, bucket);
        }
    }

    // Backward on a dedicated C++ thread while the calling task issues every bucket's all-reduce. Returns the host
    // time at which backward ended. The gradient test (overlappedBackward) and the timing program
    // (ChapelDrivenDDP) both run it.
    proc issuedBackward(ddp: borrowed NativeDDP, loss: borrowed BridgeTensor, device: int,
                        const ref strategy: DDPStrategy, ref backwardCpuStart: int(32),
                        ref backwardCpuEnd: int(32)): real {
        const backwardThread = bridgeBackwardStart(loss.handle, device: int(32));
        issueBuckets(ddp, backwardThread, strategy);
        return bridgeBackwardJoin(backwardThread, c_ptrTo(backwardCpuStart), c_ptrTo(backwardCpuEnd));
    }

    // Backward and gradient averaging for one step, with the calling task as the issuer: backward starts on
    // a dedicated C++ thread; this task polls each bucket in the strategy's issue order and enqueues its
    // all-reduce as soon as the bucket is ready; after the last bucket it blocks until backward returns.
    proc overlappedBackward(ddp: borrowed NativeDDP, loss: borrowed BridgeTensor, device: int,
                            const ref strategy: DDPStrategy): IssueReport {
        const bucketCount = ddp.numBuckets();
        bridgeNativeDdpArm(ddp.h);
        const issuerCpuBefore = bridgeCurrentCpu(): int;
        const backwardStart = bridgeNowSeconds();
        var backwardCpuStart, backwardCpuEnd: int(32);
        const backwardEnd = issuedBackward(ddp, loss, device, strategy, backwardCpuStart, backwardCpuEnd);
        const joinReturn = bridgeNowSeconds();
        const issuerCpuAfter = bridgeCurrentCpu(): int;
        bridgeNativeDdpFinish(ddp.h);
        var report = new IssueReport(buckets=bucketCount,
                                     backwardMilliseconds=(backwardEnd - backwardStart) * 1e3,
                                     joinReturnMilliseconds=(joinReturn - backwardEnd) * 1e3,
                                     issuerCpuBefore=issuerCpuBefore, issuerCpuAfter=issuerCpuAfter,
                                     backwardCpuStart=backwardCpuStart, backwardCpuEnd=backwardCpuEnd);
        for bucket in 0..<bucketCount {
            var readyTime, issueTime: real;
            var readyCpu: int(32);
            bridgeNativeDdpBucketTimes(ddp.h, bucket, c_ptrTo(readyTime), c_ptrTo(issueTime), c_ptrTo(readyCpu));
            report.largestIssueLagMilliseconds = max(report.largestIssueLagMilliseconds,
                                                     (issueTime - readyTime) * 1e3);
            if issueTime < backwardEnd then report.issuedBeforeBackwardEnd += 1;
            const hookCpu = readyCpu: int;
            report.hookCpuLowest = if report.hookCpuLowest < 0 then hookCpu else min(report.hookCpuLowest, hookCpu);
            report.hookCpuHighest = max(report.hookCpuHighest, hookCpu);
            if hookCpu == issuerCpuBefore then report.hooksOnIssuerCpu += 1;
        }
        return report;
    }

    // For the timing program (bench_chapel_ddp.chpl)
    // One rank, with the collective helpers the shared benchmark module (benchmarks/chai/BenchDdp.chpl) calls.
    // Creating it binds the calling task's thread to the rank's GPU (NcclComm).
    class ChapelRank {
        var comm: owned NcclComm;
        const rank: int;
        const worldSize: int;
        const device: int;

        proc init(ncclId: 128*uint(8), place: RankPlace) {
            this.comm = new NcclComm(ncclId, place.rank, place.worldSize, place.localGpu);
            this.rank = place.rank;
            this.worldSize = place.worldSize;
            this.device = place.localGpu;
        }
        proc barrier() do comm.barrier();
        proc allReduceSum(x: real): real do return comm.allReduceSum(x);
        proc allReduceMax(x: real): real do return comm.allReduceMax(x);
    }

    // The DDP engine of the timing program: NativeDDP's buckets, with Chapel issuing every all-reduce while
    // backward runs. The same steps as overlappedBackward, without its per-step report.
    class ChapelDrivenDDP {
        var engine: owned NativeDDP;
        const device: int;
        const strategy: DDPStrategy;

        proc init(comm: borrowed NcclComm, ref params: [] bridge_tensor_t, ref buffers: [] bridge_tensor_t,
                  bucketCapMB: real, broadcastBuffers: bool) {
            this.engine = new NativeDDP(comm, params, buffers, bucketCapMB=bucketCapMB,
                                        broadcastBuffers=broadcastBuffers);
            this.device = comm.device;
            this.strategy = new DDPStrategy(bucketCapMB);
        }
        proc preForward() do engine.preForward();
        proc postForward() do engine.postForward();
        proc backward(const ref loss) {
            bridgeNativeDdpArm(engine.h);
            var backwardCpuStart, backwardCpuEnd: int(32);
            issuedBackward(engine.borrow(), loss.borrow(), device, strategy, backwardCpuStart, backwardCpuEnd);
            bridgeNativeDdpFinish(engine.h);
        }
        proc numBuckets(): int do return engine.numBuckets();
    }

    // found by BenchDdp's generic step through the type of its group, as BridgeDist.newDDP is for the other engines
    proc newDDP(group: borrowed ChapelRank, ref params: [] bridge_tensor_t, ref buffers: [] bridge_tensor_t,
                bucketCapMB: real = 0.0, broadcastBuffers: bool = true, captureReady: bool = false) {
        if captureReady then halt("Chapel-driven DDP is eager only");
        return new ChapelDrivenDDP(group.comm.borrow(), params, buffers, bucketCapMB, broadcastBuffers);
    }
}
