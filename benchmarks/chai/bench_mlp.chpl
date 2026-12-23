// ChAI MLP training benchmark, 2-layer feedforward regression task.
// Same architecture/hyperparameters as benchmarks/pytorch/bench_mlp.py.
//   model: Linear(D_in, H) -> ReLU -> Linear(H, D_out)
//   loss: MSE
//   opt: Adam, lr=1e-3

use Tensor;
use BridgeLayers;
use CTypes;
use Time;
use Math;
use IO;

config const DIn = 128;
config const H = 256;
config const DOut = 64;
config const Batch = 32;
config const NumIters = 200;
config const WarmupIters = 10;
config const Device: string = "cpu"; // "cpu" | "gpu" device toggle

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

proc main() {
    writeln("ChAI MLP training benchmark");
    writeln("D_in=", DIn, " H=", H, " D_out=", DOut, " B=", Batch);
    writeln("warmup=", WarmupIters, " timed=", NumIters);
    writeln("device=", Device);
    writeln();

    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] using CUDA:0; defaultDeviceId=",
                Bridge.defaultDeviceId());
    }

    // Build model
    var lin1 = new BridgeLinear(DIn, H);
    var lin2 = new BridgeLinear(H, DOut);

    // Fixed input + target
    var x = randn((Batch, DIn));
    var y = randn((Batch, DOut));

    // Collect params for Adam
    var params: [0..#4] bridge_tensor_t;
    params[0] = lin1.weight.handle;
    params[1] = lin1.bias.handle;
    params[2] = lin2.weight.handle;
    params[3] = lin2.bias.handle;
    var opt = new Adam(params, lr=1.0e-3);

    // One iteration = forward + loss + backward + optimizer.step + zero_grad
    proc iter_step() {
        opt.zeroGrad();
        var h = lin1.forward(x.borrow());
        var hAct = new BridgeTensor(Bridge.relu(h.handle));
        var pred = lin2.forward(hAct.borrow());
        var loss = mseLoss(pred.borrow(), y.borrow());
        loss.backward();
        opt.step();
    }

    // Warmup
    for wi in 1..WarmupIters do iter_step();
    Bridge.cudaSync(); // GPU: drain warmup before timing; CPU: no-op

    // Time forward-only too
    var forwardTimes: [0..#NumIters] real(64);
    var stepTimes: [0..#NumIters] real(64);

    // Forward-only timing, cudaSync inside the timed region forces the wall
    // clock to include async kernel completion. On CPU it is a no-op.
    for i in 0..#NumIters {
        Bridge.cudaSync();
        var sw = new stopwatch();
        sw.start();
        var h = lin1.forward(x.borrow());
        var hAct = new BridgeTensor(Bridge.relu(h.handle));
        var pred = lin2.forward(hAct.borrow());
        Bridge.cudaSync();
        sw.stop();
        forwardTimes[i] = sw.elapsed() * 1.0e6;
    }

    // Full training-step timing
    for i in 0..#NumIters {
        Bridge.cudaSync();
        var sw = new stopwatch();
        sw.start();
        iter_step();
        Bridge.cudaSync();
        sw.stop();
        stepTimes[i] = sw.elapsed() * 1.0e6;
    }

    use Sort;
    sort(forwardTimes);
    sort(stepTimes);
    const fMean = (+ reduce forwardTimes) / NumIters;
    const sMean = (+ reduce stepTimes) / NumIters;
    var fSq: real(64) = 0; for t in forwardTimes do fSq += (t - fMean)**2;
    var sSq: real(64) = 0; for t in stepTimes    do sSq += (t - sMean)**2;
    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);
    writeln("MLP forward only",
            " mean=", fmt(fMean),
            " us  std=", fmt(sqrt(fSq / NumIters)),
            " us  p50=", fmt(forwardTimes[NumIters / 2]),
            " us  p95=", fmt(forwardTimes[(NumIters * 95) / 100]), " us");
    writeln("MLP training step (fwd+bwd+Adam)",
            " mean=", fmt(sMean),
            " us  std=", fmt(sqrt(sSq / NumIters)),
            " us  p50=", fmt(stepTimes[NumIters / 2]),
            " us  p95=", fmt(stepTimes[(NumIters * 95) / 100]), " us");
}
