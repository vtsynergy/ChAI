// ChAI multi-GPU transformer training benchmark in one process. Each Chapel task
// pins its own CUDA device and holds its own encoder layer and batch, like a rank
// of the PyTorch DDP bench, but there is no gradient all-reduce: every task trains
// independently and reports its own forward and step times.

use Tensor;
use BridgeLayers;
use CTypes;
use Time;
use Math;
use IO;

config const NGPUs = 2;
config const Batch = 4;          // per-rank batch (total = Batch * NGPUs)
config const SeqLen = 32;
config const DModel = 64;
config const NHead = 4;
config const DimFf = 256;
config const NumIters = 100;
config const WarmupIters = 10;

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

// Gradient mean across tasks, routed through the host (2N device<->host copies
// per parameter for N GPUs). Unfinished and not called from main.
proc hostAllReduceMean(ref taskParams: [] [] bridge_tensor_t,
                       const ref shapes: [] [] int) {
    const nTasks = taskParams.dim(0).size;
    const nParams = taskParams[0].dim(0).size;

    for p in 0..<nParams {
        // Pull each task's grad to CPU as a flat ndarray
        var perTaskGrad: [0..<nTasks] [shapes[p].domain] real(32);
        for t in 0..<nTasks {
            // tensorToDevice moves the grad copy to CPU (id=0)
            var cpuHandle = Bridge.tensorToDevice(taskParams[t][p], 0);
            // Pull data out
            const dim = shapes[p].size;
            Bridge.bridgeTensorCopyOut(cpuHandle,
                c_ptrTo(perTaskGrad[t]));
            Bridge.freeBridgeTensor(cpuHandle);
        }
        // Compute mean across tasks
        var meanGrad: [shapes[p].domain] real(32);
        for t in 0..<nTasks do meanGrad += perTaskGrad[t];
        meanGrad /= nTasks: real(32);
        // The mean is not written back into each task's parameter grad: that
        // needs a bridge_set_grad helper.
    }
}

// Each task runs its own forward, backward and step and reports per-task timing.
// Comparing with one GPU shows whether N tasks on N GPUs run in parallel within
// one process (the thread-local device test) or serialize on a global libtorch lock.

proc main() {
    writeln("=== ChAI data-parallel transformer (single-process multi-GPU) ===");
    writeln("NGPUs=", NGPUs, " per-rank B=", Batch,
            " total_B=", Batch * NGPUs);
    writeln("L=", SeqLen, " d_model=", DModel, " n_head=", NHead,
            " dim_ff=", DimFf);
    writeln("warmup=", WarmupIters, " timed=", NumIters);

    const nCuda = Bridge.numCudaDevices();
    if nCuda < NGPUs {
        writeln("FAIL: requested ", NGPUs, " GPUs but only ", nCuda, " visible");
        exit(1);
    }

    var perTaskFwd:  [0..<NGPUs] real(64);
    var perTaskStep: [0..<NGPUs] real(64);
    var perTaskFwdStd:  [0..<NGPUs] real(64);
    var perTaskStepStd: [0..<NGPUs] real(64);

    coforall taskIdx in 0..<NGPUs with (ref perTaskFwd, ref perTaskStep,
                                        ref perTaskFwdStd, ref perTaskStepStd) {
        Bridge.useThreadGPU(taskIdx);

        var layer = new BridgeTransformerEncoderLayer(
            dModel=DModel, nHead=NHead, dimFf=DimFf,
            dropoutP=0.0, training=true);

        var x = randn((Batch, SeqLen, DModel));
        var target = randn((Batch, SeqLen, DModel));

        var params = collectParamsArray(layer);
        var opt = new Adam(params, lr=1.0e-3);

        proc fwdOnly() {
            var outT = layer.forward(x.borrow(), Batch, SeqLen);
        }
        proc stepIter() {
            opt.zeroGrad();
            var outT = layer.forward(x.borrow(), Batch, SeqLen);
            var loss = mseLoss(outT.borrow(), target.borrow());
            loss.backward();
            opt.step();
        }

        // Warmup
        for w in 1..WarmupIters do stepIter();
        Bridge.cudaSync();

        // Forward-only timing
        var fwdTimes: [0..#NumIters] real(64);
        for i in 0..#NumIters {
            Bridge.cudaSync();
            var sw = new stopwatch(); sw.start();
            fwdOnly();
            Bridge.cudaSync();
            sw.stop();
            fwdTimes[i] = sw.elapsed() * 1.0e6;
        }
        // Step timing
        var stepTimes: [0..#NumIters] real(64);
        for i in 0..#NumIters {
            Bridge.cudaSync();
            var sw = new stopwatch(); sw.start();
            stepIter();
            Bridge.cudaSync();
            sw.stop();
            stepTimes[i] = sw.elapsed() * 1.0e6;
        }

        const fM = (+ reduce fwdTimes) / NumIters;
        const sM = (+ reduce stepTimes) / NumIters;
        var fSq: real(64) = 0;
        for t in fwdTimes do fSq += (t - fM) ** 2;
        var sSq: real(64) = 0;
        for t in stepTimes do sSq += (t - sM) ** 2;
        perTaskFwd[taskIdx]  = fM;
        perTaskStep[taskIdx] = sM;
        perTaskFwdStd[taskIdx]  = sqrt(fSq / NumIters);
        perTaskStepStd[taskIdx] = sqrt(sSq / NumIters);
    }

    writeln();
    writeln("--- Per-task timings ---");
    for t in 0..<NGPUs {
        writeln("  task ", t, "  fwd  mean=", perTaskFwd[t],
                " us  std=", perTaskFwdStd[t], " us");
        writeln("  task ", t, "  step mean=", perTaskStep[t],
                " us  std=", perTaskStepStd[t], " us");
    }

    // Reported time: max across tasks (slowest rank dominates DP step time).
    const maxFwd = max reduce perTaskFwd;
    const maxStep = max reduce perTaskStep;
    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);
    writeln();
    writeln("DP Transformer forward only          max-task mean=", fmt(maxFwd), " us");
    writeln("DP Transformer training step         max-task mean=", fmt(maxStep), " us");
    writeln("(NOTE: no all-reduce yet; this is independent-task timing.");
    writeln(" Real DP step time = max-task step + all-reduce. NCCL binding TBD.)");
}
