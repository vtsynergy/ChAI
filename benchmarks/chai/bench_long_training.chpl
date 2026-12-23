// ChAI sustained training benchmark, multi-layer transformer encoder.
//
// Trains a BERT-base-shaped stack (configurable layers and d_model) on synthetic
// data for a fixed wall-clock budget or a fixed number of steps. Progress reports
// include step time, throughput and the current loss, which shows whether
// training is making progress.
//
// Two paths:
//   UseGraphs=false (default): eager, every op is a separate kernel launch
//   UseGraphs=true: capture one training step into a CUDA graph, then
//                   replay it for every later step. Warmup must first
//                   stabilize the Adam moment-buffer addresses.

use Tensor;
use BridgeLayers;
use CTypes;
use Time;
use Math;
use IO;
use IO.FormattedIO;

// Model config (BERT-base by default)
config const NumLayers = 12;
config const Batch     = 16;
config const SeqLen    = 128;
config const DModel    = 768;
config const NHead     = 12;
config const DimFf     = 3072;

// Training config
config const MaxSeconds  = 10800;   // 3-hour default wall budget
config const MaxSteps    = 1_000_000_000;   // effectively no step cap
config const WarmupSteps = 50;      // before timing or graph capture
config const LogEvery    = 500;     // periodic progress reporting
config const LR          = 1.0e-4;

config const UseGraphs   = false;
config const Device: string = "gpu";

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

proc main() {
    writeln("=================================================================");
    writeln(" ChAI sustained training benchmark");
    writeln(" Variant       : ", if UseGraphs then "ChAI + CUDA Graphs" else "ChAI eager");
    writeln(" Architecture  : ", NumLayers, " layers  d_model=", DModel,
            "  n_head=", NHead, "  dim_ff=", DimFf);
    writeln(" Workload      : B=", Batch, "  L=", SeqLen);
    writeln(" Budget        : ", MaxSeconds, " s  /  ", MaxSteps, " steps");
    writeln(" Warmup        : ", WarmupSteps, " steps before timing");
    writeln(" Log cadence   : every ", LogEvery, " steps");
    writeln(" LR            : ", LR);
    writeln("=================================================================");

    if Device != "gpu" {
        writeln("FAIL: this benchmark requires Device=gpu");
        exit(1);
    }
    Bridge.useGPU();
    writeln("[ChAI] using CUDA:0; defaultDeviceId=", Bridge.defaultDeviceId());

    // Build model + fixed input/target
    var enc = new BridgeTransformerEncoder(
        dModel=DModel, nHead=NHead, numLayers=NumLayers,
        dimFf=DimFf, dropoutP=0.0, training=true);
    var x      = randn((Batch, SeqLen, DModel));
    var target = randn((Batch, SeqLen, DModel));
    var params = collectParamsArray(enc);
    var opt    = new Adam(params, lr=LR);

    writeln("Total parameter tensors: ", params.size);

    proc stepIter() {
        opt.zeroGrad();
        var pred = enc.forward(x.borrow(), Batch, SeqLen);
        var loss = mseLoss(pred.borrow(), target.borrow());
        loss.backward();
        opt.step();
    }

    // Snapshot the loss without including the host-sync overhead in the
    // step time itself. Called sparingly (every LogEvery steps).
    proc snapshotLoss(): real(32) {
        var pred = enc.forward(x.borrow(), Batch, SeqLen);
        var loss = mseLoss(pred.borrow(), target.borrow());
        Bridge.cudaSync();
        return loss.item();
    }

    // Warmup, also pre-allocates Adam moment buffers so capture-mode
    // doesn't see new cudaMallocs inside the captured region.
    writeln("\nWarming up (", WarmupSteps, " steps)...");
    for w in 1..WarmupSteps do stepIter();
    Bridge.cudaSync();

    // Optionally capture into a CUDA graph.
    var graph = new owned Bridge.CudaGraph();
    if UseGraphs {
        writeln("Capturing CUDA graph of one full training step...");
        graph.captureBegin();
        stepIter();
        graph.captureEnd();
        Bridge.cudaSync();
        writeln("Capture complete.");
    }

    writeln("\n--- Training begins ---");
    const trainStart = timeSinceEpoch().totalSeconds();
    var totalStartSw = new stopwatch(); totalStartSw.start();

    var step = 0;
    var lastLogStep = 0;
    var lastLogTime = trainStart;
    var earlyLoss: real(32) = -1.0;
    var lateLoss: real(32) = -1.0;

    while true {
        Bridge.cudaSync();
        // Hot iteration
        if UseGraphs then graph.replay();
                     else stepIter();
        step += 1;

        // Periodic progress + early-exit checks
        if step % LogEvery == 0 {
            Bridge.cudaSync();
            const now = timeSinceEpoch().totalSeconds();
            const stepsSinceLog = step - lastLogStep;
            const dt = now - lastLogTime;
            const stepsPerSec = stepsSinceLog: real(64) / dt;
            const usPerStep   = (dt * 1.0e6) / stepsSinceLog: real(64);
            const elapsed     = now - trainStart;

            const lossNow = snapshotLoss();
            if earlyLoss < 0 then earlyLoss = lossNow;
            lateLoss = lossNow;

            try! writef("[step %i] elapsed=%.1dr s  loss=%.4dr  step=%.2dr us  thru=%.1dr steps/s\n",
                  step, elapsed, lossNow, usPerStep, stepsPerSec);
            stdout.flush();

            lastLogStep = step;
            lastLogTime = now;

            if elapsed >= MaxSeconds then break;
        }
        if step >= MaxSteps then break;
    }

    Bridge.cudaSync();
    totalStartSw.stop();
    const totalElapsed = totalStartSw.elapsed();

    writeln("\n--- Training complete ---");
    try! writef("Total steps     : %i\n", step);
    try! writef("Wall time       : %.2dr s\n", totalElapsed);
    try! writef("Avg step time   : %.2dr us\n", (totalElapsed * 1.0e6) / step: real(64));
    try! writef("Throughput      : %.1dr steps/s\n", step: real(64) / totalElapsed);
    try! writef("Initial loss    : %.4dr\n", earlyLoss);
    try! writef("Final loss      : %.4dr\n", lateLoss);
    try! writef("Loss decreased  : %s\n", (lateLoss < earlyLoss): string);
}
