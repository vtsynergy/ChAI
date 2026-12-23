// ChAI per-phase front-end profiling.
//
// Splits the host (front-end) cost of a GPT training step into phases:
//   zero_grad | forward(+reshape) | loss | backward | optimizer.step
// Each phase is timed on the host with no device sync inside the step, so each
// number is the CPU cost of enqueuing that phase's kernels plus host-side work
// (autograd traversal in backward, the per-tensor optimizer loop). One cudaSync at
// the end of each iteration keeps a steady state. A second, sync-fenced loop times
// the full step, which gives the front-end fraction (host_sum / full_step).
//
// ChAI and PyTorch dispatch the same libtorch kernels, so the per-phase difference
// between the two front-ends is front-end overhead, not compute.
// PyTorch twin: benchmarks/pytorch/bench_profile.py (same phases and timing).
//
// GPT config matches benchmarks/profile/profile_gpt.sh.
// Build: bash ./chai_build.sh benchmarks/chai/bench_profile.chpl bench_profile --no-bridge
// Run  : build/bench_profile -sDevice=gpu -sAdamMode=fused -sEmbDim=512 -sNumLayers=4

use BridgeLM;
use CTypes;
use Time;
use Math;
use Sort;
use IO;

config const Device      = "gpu";
config const NumIters    = 100;        // steady-state timed iters
config const WarmupIters  = 30;        // exclude lazy init / autotune
config const AdamMode    = "pertensor"; // "pertensor" | "fused"
config const Tag         = "";

config const Batch     = 16;
config const SeqLen    = 128;
config const EmbDim    = 512;
config const NHead     = 8;
config const NumLayers = 4;
config const DimFf     = 2048;
config const Vocab     = 512;
config const MaxLen    = 512;

proc randLabels(n: int, numClasses: int): owned BridgeTensor {
    var labels: [0..#n] int(64);
    for i in 0..#n do labels[i] = (i % numClasses): int(64);
    var sizes: [0..#1] uint(32) = [n: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(labels): c_ptr(int(64)), c_ptrTo(sizes), 1: uint(32)));
}
proc randIndices(B: int, L: int, vocab: int): owned BridgeTensor {
    var idx: [0..#(B * L)] int(64);
    for i in 0..#(B * L) do idx[i] = (i % vocab): int(64);
    var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sizes), 2: uint(32)));
}
proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}
proc makeOptimizer(const ref params: [] bridge_tensor_t, lr: real(64)): owned BridgeOptimizer {
    select AdamMode {
        when "fused"     do return new FusedAdam(params, lr=lr): owned BridgeOptimizer;
        when "pertensor" do return new Adam(params, lr=lr): owned BridgeOptimizer;
        otherwise do halt("unknown AdamMode: " + AdamMode);
    }
}
proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

// mean + p50 of a sample array (microseconds)
proc stats(ref a: [] real(64)): (real(64), real(64)) {
    const m = (+ reduce a) / a.size;
    var s = a; sort(s);
    return (m, s[a.size/2]);
}

proc main() {
    writeln("=== ChAI PER-PHASE front-end profile ===  tag=", Tag);
    writeln("device=", Device, " B=", Batch, " L=", SeqLen, " dModel=", EmbDim,
            " nHead=", NHead, " layers=", NumLayers, " ff=", DimFf,
            " vocab=", Vocab, " adam=", AdamMode);
    if Device == "gpu" { Bridge.useGPU(); } else { Bridge.useCPU(); }

    var model = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead,
                              numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen,
                              dropoutP=0.0, training=true);
    var idx    = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt    = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);

    // Warmup (lazy init, cuBLAS and cuDNN autotune)
    for wi in 1..WarmupIters {
        opt.zeroGrad();
        var o = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();

    // Loop A: per-phase host dispatch time (no sync inside the step)
    var zT, fT, lT, bT, oT: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        var sw = new stopwatch();
        sw.start(); opt.zeroGrad();                                   sw.stop(); zT[i] = sw.elapsed()*1.0e6;
        sw.clear();
        sw.start(); var o = model.forward(idx.borrow(), Batch, SeqLen);
                    var flat = reshape2(o.borrow(), Batch*SeqLen, Vocab); sw.stop(); fT[i] = sw.elapsed()*1.0e6;
        sw.clear();
        sw.start(); var loss = crossEntropyLoss(flat.borrow(), target.borrow()); sw.stop(); lT[i] = sw.elapsed()*1.0e6;
        sw.clear();
        sw.start(); loss.backward();                                  sw.stop(); bT[i] = sw.elapsed()*1.0e6;
        sw.clear();
        sw.start(); opt.step();                                       sw.stop(); oT[i] = sw.elapsed()*1.0e6;
        Bridge.cudaSync();   // drain before next iter (keeps steady state, bounds the async queue)
    }

    // Loop B: full end-to-end step (sync-fenced)
    var stepT: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch, SeqLen);
          var flat = reshape2(o.borrow(), Batch*SeqLen, Vocab);
          var loss = crossEntropyLoss(flat.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepT[i] = sw.elapsed()*1.0e6;
    }

    const (zm, zp) = stats(zT);
    const (fm, fp) = stats(fT);
    const (lm, lp) = stats(lT);
    const (bm, bp) = stats(bT);
    const (om, op) = stats(oT);
    const (sm, sp) = stats(stepT);
    const hostSum = zm + fm + lm + bm + om;

    writeln();
    writeln("--- per-phase HOST-dispatch time (us, mean / p50) ---");
    writeln("  zero_grad   ", fmt(zm), " / ", fmt(zp));
    writeln("  forward     ", fmt(fm), " / ", fmt(fp));
    writeln("  loss        ", fmt(lm), " / ", fmt(lp));
    writeln("  backward    ", fmt(bm), " / ", fmt(bp));
    writeln("  optim.step  ", fmt(om), " / ", fmt(op));
    writeln("  HOST TOTAL  ", fmt(hostSum));
    writeln("  full step   ", fmt(sm), " / ", fmt(sp), "  (sync-fenced end-to-end)");
    writeln("  front-end fraction = HOST_TOTAL/full_step = ", fmt(hostSum/sm));
    writeln();
    // machine-parseable
    writeln("PHASE tag=", Tag, " front=chai adam=", AdamMode, " dModel=", EmbDim,
            " layers=", NumLayers,
            " zero_grad=", fmt(zm), " forward=", fmt(fm), " loss=", fmt(lm),
            " backward=", fmt(bm), " optim=", fmt(om),
            " host_total=", fmt(hostSum), " full_step=", fmt(sm),
            " frontend_frac=", fmt(hostSum/sm));
    writeln("=== DONE tag=", Tag, " ===");
}
