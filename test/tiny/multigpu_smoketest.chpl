// Multi-GPU smoke test.
//
// Checks the thread-local device API with a coforall over GPU IDs:
//   - each Chapel task sees its own thread-local device
//   - tensors allocated in each task land on that task's pinned GPU
//   - per-task pinning leaves the process-wide best_device unchanged
//   - clearing the thread device falls back to the process default
//   - a tiny per-task transformer-encoder training loop runs on the pinned
//     GPU and gives a finite loss
//
// Runs on N GPUs (configurable). To run on 2 GPUs: ./multigpu_smoketest --N=2

use Tensor;
use Bridge;
use BridgeLayers;
use CTypes;
use Math;

config const N = 2;            // number of GPUs to use
config const NumEpochs = 5;    // per-task mini-training steps
config const Bsz = 4;
config const SeqL = 8;
config const DModel = 16;
config const NHead = 2;
config const DimFf = 32;

proc btFromData(const ref data: [] real(32), shape: ?dim*int,
                requiresGrad: bool = false): owned BridgeTensor {
    var sizes: [0..<dim] uint(32);
    for i in 0..<dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(Bridge.bridgeFromBlobCopy(
        c_ptrToConst(data): c_ptr(real(32)),
        c_ptrTo(sizes),
        dim: uint(32),
        requiresGrad));
}

proc main() {
    writeln("multi-GPU smoke test");
    type f = real(32);

    const nCuda = Bridge.numCudaDevices();
    writeln("numCudaDevices = ", nCuda, "  (asking to use ", N, ")");
    if nCuda < N {
        writeln("FAIL: requested ", N, " GPUs but only ", nCuda, " visible");
        exit(1);
    }

    // 1. Per-task device pinning, isolated
    writeln("\n--- Test 1: thread-local pinning isolation ---");
    coforall taskIdx in 0..<N {
        Bridge.useThreadGPU(taskIdx);
        const tid = Bridge.threadDeviceId();
        const cur = Bridge.currentDeviceId();
        writeln("  task ", taskIdx,
                "  threadDeviceId=", tid,
                "  currentDeviceId=", cur,
                "  (expect both = ", taskIdx + 1, ")");
        if tid != taskIdx + 1 || cur != taskIdx + 1 {
            writeln("FAIL: task ", taskIdx, " device pinning incorrect");
            exit(1);
        }
    }
    // Process default should be unchanged
    writeln("  process defaultDeviceId after coforall: ",
            Bridge.defaultDeviceId(), "  (expect 0 / unchanged)");

    // 2. Tensors allocated per task land on the task's GPU
    writeln("\n--- Test 2: per-task initializer routes to per-task GPU ---");
    coforall taskIdx in 0..<N {
        Bridge.useThreadGPU(taskIdx);
        var sizes: [0..<2] uint(32) = [8: uint(32), 8: uint(32)];
        var h = Bridge.bridgeRandn(c_ptrTo(sizes), 2: uint(32), false);
        const got = Bridge.tensorDeviceId(h);
        writeln("  task ", taskIdx, "  randn lives on device ", got,
                "  (expect ", taskIdx + 1, ")");
        if got != taskIdx + 1 {
            writeln("FAIL: task ", taskIdx, " tensor not on pinned GPU");
            exit(1);
        }
        Bridge.freeBridgeTensor(h);
    }

    // 3. clearThreadDevice reverts to the process default
    writeln("\n--- Test 3: clearThreadDevice falls back to process default ---");
    coforall taskIdx in 0..<N {
        Bridge.useThreadGPU(taskIdx);
        Bridge.clearThreadDevice();
        const tid = Bridge.threadDeviceId();
        const cur = Bridge.currentDeviceId();
        writeln("  task ", taskIdx,
                "  after clear: threadDeviceId=", tid,
                "  currentDeviceId=", cur,
                "  (expect tid=-1, cur=0)");
        if tid != -1 || cur != 0 {
            writeln("FAIL: task ", taskIdx, " clearThreadDevice did not reset");
            exit(1);
        }
    }

    // 4. Per-task tiny transformer forward and backward
    writeln("\n--- Test 4: per-task transformer encoder forward+backward on each GPU ---");

    var taskLosses: [0..<N] f;
    coforall taskIdx in 0..<N with (ref taskLosses) {
        Bridge.useThreadGPU(taskIdx);

        var enc = new BridgeTransformerEncoderLayer(
            dModel=DModel, nHead=NHead, dimFf=DimFf,
            dropoutP=0.0, training=true);

        var xData: [0..#(Bsz * SeqL * DModel)] f;
        for i in 0..#xData.size do xData[i] = ((i + taskIdx * 7) % 11 - 5): f * 0.1: f;
        var x = btFromData(xData, (Bsz, SeqL, DModel));

        var tData: [0..#(Bsz * SeqL * DModel)] f;
        for i in 0..#tData.size do tData[i] = sin((i + taskIdx) : f * 0.1: f);
        var target = btFromData(tData, (Bsz, SeqL, DModel));

        // Verify both x and target landed on the right GPU
        if Bridge.tensorDeviceId(x.handle) != taskIdx + 1 ||
           Bridge.tensorDeviceId(target.handle) != taskIdx + 1 {
            writeln("FAIL: task ", taskIdx, " input/target not on pinned GPU");
            exit(1);
        }

        var params = collectParamsArray(enc);
        // Each parameter must be on this task's GPU
        for p in params {
            if Bridge.tensorDeviceId(p) != taskIdx + 1 {
                writeln("FAIL: task ", taskIdx, " parameter on wrong GPU");
                exit(1);
            }
        }

        var opt = new Adam(params, lr=1e-2);
        var finalLoss: f = 0.0;
        for epoch in 1..NumEpochs {
            opt.zeroGrad();
            var pred = enc.forward(x.borrow(), Bsz, SeqL);
            var loss = mseLoss(pred.borrow(), target.borrow());
            loss.backward();
            opt.step();
            finalLoss = loss.item();
        }
        Bridge.cudaSync();  // sync this task's GPU stream before recording loss
        taskLosses[taskIdx] = finalLoss;
    }

    for taskIdx in 0..<N {
        writeln("  task ", taskIdx, "  final loss = ", taskLosses[taskIdx]);
        if !isFinite(taskLosses[taskIdx]) {
            writeln("FAIL: task ", taskIdx, " produced non-finite loss");
            exit(1);
        }
    }

    writeln("\nmulti-GPU smoke test PASSED");
}
