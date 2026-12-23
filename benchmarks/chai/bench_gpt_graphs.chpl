// ChAI GPT benchmark, CUDA Graphs path. Captures the training step (forward,
// backward and per-tensor Adam) into a CUDA graph after warmup, then replays it
// for timing. The PyTorch counterpart is torch.compile(mode='reduce-overhead'),
// which also uses CUDA Graphs to remove per-op launch overhead. ChAI has no
// Inductor-style fusion, so this measures the effect of graph capture alone.
// -sCaptureMode=fwd|step.

use BridgeLayers;
use BridgeLM;
use CTypes;
use Time;
use Math;
use IO;
use Sort;

config const Batch = 16;
config const SeqLen = 256;
config const Vocab = 512;
config const DModel = 512;
config const NHead = 8;
config const NumLayers = 8;
config const DimFf = 2048;
config const NumIters = 40;
config const WarmupIters = 20;
config const CaptureMode: string = "step";
config const Device: string = "gpu";

proc main() {
    writeln("ChAI GPT benchmark (CUDA Graphs)");
    writeln("B=", Batch, " L=", SeqLen, " d_model=", DModel, " n_head=", NHead,
            " layers=", NumLayers, " dim_ff=", DimFf, " capture=", CaptureMode);
    if Device != "gpu" { writeln("FAIL: CUDA Graphs require -sDevice=gpu"); exit(1); }
    Bridge.useGPU();

    var model = new BridgeGPT(vocabSize=Vocab, dModel=DModel, nHead=NHead,
                              numLayers=NumLayers, dimFf=DimFf, maxLen=SeqLen,
                              dropoutP=0.0, training=true);
    const BL = Batch * SeqLen;
    var idxBuf: [0..#BL] int(64); for i in 0..#BL do idxBuf[i] = (i % Vocab): int(64);
    var tgtBuf: [0..#BL] int(64); for i in 0..#BL do tgtBuf[i] = ((i*7+1) % Vocab): int(64);
    var idxSizes: [0..#2] uint(32) = [Batch: uint(32), SeqLen: uint(32)];
    var tgtSizes: [0..#1] uint(32) = [BL: uint(32)];
    var idx = new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(idxBuf): c_ptr(int(64)), c_ptrTo(idxSizes), 2: uint(32)));
    var target = new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(tgtBuf): c_ptr(int(64)), c_ptrTo(tgtSizes), 1: uint(32)));
    var params = collectParamsArray(model);
    var opt = new Adam(params, lr=1.0e-3);

    proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
        var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
        return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
    }
    proc fwdOnce() { var o = model.forward(idx.borrow(), Batch, SeqLen); }
    proc stepOnce() {
        opt.zeroGrad();
        var o = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(o.borrow(), BL, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward();
        opt.step();
    }

    writeln("Warming up (", WarmupIters, " iters)...");
    for w in 1..WarmupIters do stepOnce();
    Bridge.cudaSync();

    var graph = new owned Bridge.CudaGraph();
    writeln("Capturing (mode=", CaptureMode, ")...");
    graph.captureBegin();
    if CaptureMode == "fwd" then fwdOnce(); else stepOnce();
    graph.captureEnd();
    Bridge.cudaSync();
    writeln("Capture complete.");

    var times: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        graph.replay();
        Bridge.cudaSync(); sw.stop();
        times[i] = sw.elapsed() * 1.0e6;
    }
    sort(times);
    const mn = (+ reduce times) / NumIters;
    var sq: real(64) = 0; for t in times do sq += (t - mn) ** 2;
    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);
    const nm = if CaptureMode == "fwd" then "GPT forward only (CUDA Graphs)"
                                       else "GPT training step (fwd+bwd+opt) (CUDA Graphs)";
    writeln(nm, " mean=", fmt(mn), " us  std=", fmt(sqrt(sq / NumIters)),
            " us  p50=", fmt(times[NumIters/2]), " us  p95=", fmt(times[(NumIters*95)/100]), " us");
    writeln("GPT-graphs throughput: train=", fmt(BL: real(64) * 1.0e6 / mn), " tok/s");
    writeln("params=", params.size);
}
