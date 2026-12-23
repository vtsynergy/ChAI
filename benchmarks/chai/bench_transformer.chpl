// ChAI transformer encoder-layer training benchmark.
// Matches benchmarks/pytorch/bench_transformer.py architecturally.
//   Pre-LN encoder layer:
//     x = x + dropout(self_attn(LN1(x)))
//     x = x + dropout(linear2(ReLU(linear1(LN2(x)))))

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
config const WarmupIters = 5;
config const Device: string = "cpu"; // "cpu" | "gpu" device toggle

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

proc main() {
    writeln("ChAI Transformer encoder-layer training benchmark");
    writeln("B=", Batch, " L=", SeqLen, " d_model=", DModel,
            " n_head=", NHead, " dim_ff=", DimFf);
    writeln("warmup=", WarmupIters, " timed=", NumIters);
    writeln("device=", Device);
    writeln();

    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] using CUDA:0; defaultDeviceId=",
                Bridge.defaultDeviceId());
    }

    var layer = new BridgeTransformerEncoderLayer(
        dModel=DModel, nHead=NHead, dimFf=DimFf, dropoutP=0.0, training=true);

    var x = randn((Batch, SeqLen, DModel));
    var target = randn((Batch, SeqLen, DModel));

    var params = collectParamsArray(layer);
    var opt = new Adam(params, lr=1.0e-3);

    proc fwd() {
        var outT = layer.forward(x.borrow(), Batch, SeqLen);
    }

    proc step_iter() {
        opt.zeroGrad();
        var outT = layer.forward(x.borrow(), Batch, SeqLen);
        var loss = mseLoss(outT.borrow(), target.borrow());
        loss.backward();
        opt.step();
    }

    // Warmup
    for wi in 1..WarmupIters do step_iter();
    Bridge.cudaSync();

    // Forward timing
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync();
        var sw = new stopwatch(); sw.start();
        fwd();
        Bridge.cudaSync();
        sw.stop();
        fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    // Training-step timing
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync();
        var sw = new stopwatch(); sw.start();
        step_iter();
        Bridge.cudaSync();
        sw.stop();
        stepTimes[i] = sw.elapsed() * 1.0e6;
    }

    use Sort;
    sort(fwdTimes); sort(stepTimes);
    const fMean = (+ reduce fwdTimes) / NumIters;
    const sMean = (+ reduce stepTimes) / NumIters;
    var fSq: real(64) = 0; for t in fwdTimes do fSq += (t - fMean)**2;
    var sSq: real(64) = 0; for t in stepTimes do sSq += (t - sMean)**2;
    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);
    writeln("Transformer encoder forward only",
            " mean=", fmt(fMean),
            " us  std=", fmt(sqrt(fSq / NumIters)),
            " us  p50=", fmt(fwdTimes[NumIters / 2]),
            " us  p95=", fmt(fwdTimes[(NumIters * 95) / 100]), " us");
    writeln("Transformer training step (fwd+bwd+Adam)",
            " mean=", fmt(sMean),
            " us  std=", fmt(sqrt(sSq / NumIters)),
            " us  p50=", fmt(stepTimes[NumIters / 2]),
            " us  p95=", fmt(stepTimes[(NumIters * 95) / 100]), " us");
    writeln("Total parameter tensors: ", params.size);
}
