// ChAI Transformer encoder-layer benchmark, CUDA Graphs path.
// Captures the forward (or the forward, backward and optimizer step) into a
// CUDA graph and replays it for timing. The PyTorch counterpart is
// torch.compile(mode='reduce-overhead'), which also uses CUDA Graphs. ChAI
// does not do Inductor's kernel fusion; graph replay removes the per-op launch
// overhead, which dominates at small and medium transformer sizes.
//
// Two modes (-sCaptureMode):
//   "fwd"   capture the forward only.
//   "step"  capture the forward, backward and Adam step. Adam allocates its
//           moment buffers on its first step, and capture fails if it sees an
//           allocation, so the warmup runs first until allocations are stable.

use Tensor;
use BridgeLayers;
use CTypes;
use Time;
use Math;
use IO;

config const Batch = 4;
config const SeqLen = 32;
config const DModel = 64;
config const NHead = 4;
config const DimFf = 256;
config const NumIters = 100;
config const WarmupIters = 20; // higher warmup for Adam state to stabilize
config const Device: string = "gpu";
config const CaptureMode: string = "step"; // "fwd" or "step"

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

proc main() {
    writeln("ChAI Transformer encoder-layer benchmark (CUDA Graphs)");
    writeln("B=", Batch, " L=", SeqLen, " d_model=", DModel,
            " n_head=", NHead, " dim_ff=", DimFf);
    writeln("warmup=", WarmupIters, " timed=", NumIters,
            "  device=", Device, "  capture=", CaptureMode);
    writeln();

    if Device != "gpu" {
        writeln("FAIL: CUDA Graphs require GPU mode (set -sDevice=gpu)");
        exit(1);
    }
    Bridge.useGPU();
    writeln("[ChAI] using CUDA:0; defaultDeviceId=",
            Bridge.defaultDeviceId());

    var layer = new BridgeTransformerEncoderLayer(
        dModel=DModel, nHead=NHead, dimFf=DimFf, dropoutP=0.0, training=true);

    var x = randn((Batch, SeqLen, DModel));
    var target = randn((Batch, SeqLen, DModel));

    var params = collectParamsArray(layer);
    var opt = new Adam(params, lr=1.0e-3);

    proc fwdOnce() {
        var outT = layer.forward(x.borrow(), Batch, SeqLen);
    }
    proc stepOnce() {
        opt.zeroGrad();
        var outT = layer.forward(x.borrow(), Batch, SeqLen);
        var loss = mseLoss(outT.borrow(), target.borrow());
        loss.backward();
        opt.step();
    }

    // Warmup, Adam moment buffers are first allocated here. The capture has
    // to happen after this or the graph capture sees a cudaMalloc.
    writeln("Warming up (", WarmupIters, " iterations)...");
    for w in 1..WarmupIters do stepOnce();
    Bridge.cudaSync();

    var graph = new owned Bridge.CudaGraph();
    writeln("Capturing graph (mode=", CaptureMode, ")...");
    graph.captureBegin();
    if CaptureMode == "fwd" then fwdOnce();
                            else stepOnce();
    graph.captureEnd();
    Bridge.cudaSync();
    writeln("Capture complete.");

    // Time replays
    var times: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync();
        var sw = new stopwatch(); sw.start();
        graph.replay();
        Bridge.cudaSync();
        sw.stop();
        times[i] = sw.elapsed() * 1.0e6;
    }

    use Sort;
    sort(times);
    const mn = (+ reduce times) / NumIters;
    var sq: real(64) = 0;
    for t in times do sq += (t - mn) ** 2;
    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);
    const benchName = if CaptureMode == "fwd"
        then "Transformer encoder forward only (CUDA Graphs)"
        else "Transformer training step (fwd+bwd+Adam) (CUDA Graphs)";
    writeln(benchName,
            " mean=", fmt(mn),
            " us  std=", fmt(sqrt(sq / NumIters)),
            " us  p50=", fmt(times[NumIters / 2]),
            " us  p95=", fmt(times[(NumIters * 95) / 100]), " us");
    writeln("Total parameter tensors: ", params.size);
}
