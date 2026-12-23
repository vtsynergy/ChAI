// End-to-end check of operator fusion through the Chapel model code. Run with
// -sFuseOps=true [-sChannelsLast=true]. Each step, on the same model and batch,
// computes the loss with the fused kernels switched off at runtime (the unfused
// ATen chain), then with them on, followed by backward and a fused Adam step on
// the fused path. The two losses must agree at every step of a trajectory driven
// by fused gradients.
// The allowed gap comes from three measures of fp32 noise on the same weights:
// cuDNN vs native BN, a 1-ulp input perturbation, and the unfused fp32 loss's own
// error against an fp64 forward pass. The fused fp32 loss is also checked against
// the fp64 loss directly (it must be about as accurate as unfused).
// Gradients: at step 1 the fused gradients of all parameters are compared with an
// fp64 backward pass and must be about as accurate as the unfused fp32 gradients.
// The per-step loss comparison only exercises the forward pass, since both losses
// are evaluated on the same weights.

use Bridge;
use BridgeLayers;
use BridgeVision;
use BridgeZoo;
use BridgeDenseNet;
use BridgeSqueezeNet;
use BridgeGoogLeNet;
use BridgeNiN;
use BridgeViT;
use BridgeMLPMixer;
use BridgeLM;
use BridgeBERT;
use BridgeIO;
use CTypes;
use Math;
use List;
use IO;

config const B = 16;
config const Steps = 8;
// Step 1 compares fused vs unfused on freshly initialised weights: any wiring
// error (wrong residual, missing ReLU/bias) shows up here as an O(1) gap.
// Later steps are judged against the step-1 loss scale, because training
// drives the loss towards 0 (memorising B samples), where relative error vs
// the current loss is dominated by amplified fp32 rounding through the stack.
config const Tol1 = 1e-4;     // step-1 relative tolerance
config const TolTraj = 1e-3;  // max |fused-unfused| over the run / step-1 loss
// Gradient: rel error vs fp64 always allowed below TolG. Any change of fp32
// summation order (fused vs unfused, but equally fp32 vs fp64) occasionally
// flips a ReLU whose input is within rounding of 0: the forward output barely
// moves but that unit's gradient appears or vanishes, giving 1e-3..1e-2 errors
// in the flat gradient. Such flips hit the unfused fp32 path as often as the
// fused one (test with several -sSeed values); a real bug gives O(1) errors.
config const TolG = 2e-2;
config const Seed = 1;
// TF32 convolutions (libtorch's default) add ~1e-3 relative rounding per conv,
// which deep BN networks amplify into tens of percent of gradient noise; the
// check runs in true fp32 unless -sTF32=true.
config const TF32 = false;
config const Verbose = true;
config const Only = "";          // run only the model with this name
config const PerParam = false;   // per-parameter gradient errors vs fp64

// Unfused loss on the current weights (no backward).
proc unfusedLoss(ref model, const ref x: borrowed BridgeTensor,
                 const ref target: borrowed BridgeTensor): real {
    bridgeSetFusedOpsEnabled(false);
    var o = model.forward(x, B);
    var l = crossEntropyLoss(o.borrow(), target);
    const v: real = l.item();
    bridgeSetFusedOpsEnabled(true);
    return v;
}

// Unfused forward + backward on the current weights; returns the loss and
// leaves the gradients in the parameters' .grad.
proc unfusedLossBackward(ref model, const ref x: borrowed BridgeTensor,
                         const ref target: borrowed BridgeTensor): real {
    bridgeSetFusedOpsEnabled(false);
    var o = model.forward(x, B);
    var l = crossEntropyLoss(o.borrow(), target);
    const v: real = l.item();
    l.backward();
    bridgeSetFusedOpsEnabled(true);
    return v;
}

proc gradsOf(ref model): owned BridgeTensor {
    var ps = collectParamsArray(model);
    return new BridgeTensor(bridgeGradsFlat(c_ptrTo(ps), ps.size: c_int));
}

// Token-level LM (GPT, BERT) behind the vision interface: forward(idx [B, L], B)
// -> logits [B*L, V]; the sinusoidal position table is its only buffer.
class SeqLM {
    var m;
    const L: int, V: int;
    proc init(in m, L: int, V: int) { this.m = m; this.L = L; this.V = V; }
    proc forward(const ref x: borrowed BridgeTensor, Bsz: int): owned BridgeTensor {
        var o = m.forward(x, Bsz, L);
        var sizes: [0..#2] int(64) = [(Bsz * L): int(64), V: int(64)];
        return new BridgeTensor(bridgeReshape(o.handle, c_ptrTo(sizes), 2: uint(32)));
    }
    proc collectParams(ref into: list(bridge_tensor_t)) { m.collectParams(into); }
    proc collectBuffers(ref into: list(bridge_tensor_t)) { into.pushBack(m.posEnc.handle); }
}

proc makeInput(H: int, seqL: int, vocab: int): owned BridgeTensor {
    if seqL > 0 {
        var idx: [0..#(B * seqL)] int(64);
        for i in 0..#(B * seqL) do idx[i] = ((i * 7919 + 13) % vocab): int(64);
        var sz: [0..#2] uint(32) = [B: uint(32), seqL: uint(32)];
        return new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sz), 2: uint(32)));
    }
    var sizes: [0..#4] uint(32) = [B: uint(32), 3: uint(32), H: uint(32), H: uint(32)];
    var x = new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 4: uint(32), false));
    if ChannelsLast then x = new BridgeTensor(bridgeToChannelsLast(x.handle));
    return x;
}

// fp64 reference on the current weights: the unfused forward + backward with
// every parameter, buffer and the input cast to float64 in place, then cast
// back (fp32 -> fp64 -> fp32 is exact; .grad is dropped). Returns the loss and
// the flat float64 gradient in g64.
proc fp64Ref(ref model, const ref x: borrowed BridgeTensor,
             const ref target: borrowed BridgeTensor, ref g64: owned BridgeTensor?,
             castX: bool = true): real {
    var ps = collectParamsArray(model), bs = collectBuffersArray(model);
    for h in ps do bridgeParamSetDouble(h, true);
    for h in bs do bridgeParamSetDouble(h, true);
    if castX then bridgeParamSetDouble(x.handle, true);   // token indices stay int64
    const v = unfusedLossBackward(model, x, target);
    g64 = gradsOf(model);
    for h in ps do bridgeParamSetDouble(h, false);
    for h in bs do bridgeParamSetDouble(h, false);
    if castX then bridgeParamSetDouble(x.handle, false);
    return v;
}

// Per-parameter gradient error vs fp64 (fused and unfused), one line each.
proc perParam(ref model, gF: borrowed BridgeTensor, gU: borrowed BridgeTensor,
              g64: borrowed BridgeTensor) {
    var ps = collectParamsArray(model);
    const n = ps.size;
    var rF, rU, nb: [0..#n] real;
    var sz: [0..#(4*n)] int(64);
    bridgeRelDiffParts(gF.handle, g64.handle, c_ptrTo(ps), n: c_int, c_ptrTo(rF), c_ptrTo(nb), c_ptrTo(sz));
    bridgeRelDiffParts(gU.handle, g64.handle, c_ptrTo(ps), n: c_int, c_ptrTo(rU), c_ptrTo(nb), c_ptrTo(sz));
    for i in 0..#n do
        writeln("    p", i, " [", sz[4*i], ",", sz[4*i+1], ",", sz[4*i+2], ",", sz[4*i+3], "]  |g64|=", nb[i],
                "  err unfused=", rU[i], "  fused=", rF[i], if rF[i] > 10.0 * rU[i] + 1e-6 then "   <<<" else "");
}

proc randLabels(n: int, numClasses: int): owned BridgeTensor {
    var labels: [0..#n] int(64);
    for i in 0..#n do labels[i] = (i % numClasses): int(64);
    var sizes: [0..#1] uint(32) = [n: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(labels): c_ptr(int(64)), c_ptrTo(sizes), 1: uint(32)));
}

// seqL > 0: token model (SeqLM) with sequence length seqL and vocab size vocab.
proc check(ref model, name: string, H: int = 32, seqL: int = 0, vocab: int = 0): bool {
    var x = makeInput(H, seqL, vocab);
    var target = if seqL > 0 then randLabels(B * seqL, vocab) else randLabels(B, 10);
    var params = collectParamsArray(model);
    var opt = new FusedAdam(params, lr=1e-3);
    var worstAbs = 0.0, rel1 = 0.0, first = 0.0, last = 0.0, errF = 0.0;
    var gRel = 0.0, errGF = 0.0;
    // Noise-floor controls on the fresh weights, both unfused:
    //  (a) cuDNN BN vs ATen-native BN   (b) input perturbed by ~1 ulp.
    const l0 = unfusedLoss(model, x.borrow(), target.borrow());
    bridgeSetBnCudnn(false);
    const lNative = unfusedLoss(model, x.borrow(), target.borrow());
    bridgeSetBnCudnn(true);
    var ctlUlp = 0.0;   // (no 1-ulp control for integer token inputs)
    if seqL == 0 {
        var xp = new BridgeTensor(bridgeMulScalar(x.handle, 1.0 + 2.0**(-23)));
        const lUlp = unfusedLoss(model, xp.borrow(), target.borrow());
        ctlUlp = abs(lUlp - l0) / abs(l0);
    }
    const ctlBn = abs(lNative - l0) / abs(l0);
    var g64: owned BridgeTensor?;
    const l64 = fp64Ref(model, x.borrow(), target.borrow(), g64, castX=(seqL == 0));   // drops .grad
    const errU = abs(l0 - l64) / abs(l64);   // unfused fp32 vs fp64
    unfusedLossBackward(model, x.borrow(), target.borrow());
    var gU = gradsOf(model);
    const errGU = bridgeRelDiff(gU.handle, g64!.handle);
    for s in 1..Steps {
        bridgeSetFusedOpsEnabled(false);
        var lref: real;
        { var o = model.forward(x.borrow(), B);
          var l = crossEntropyLoss(o.borrow(), target.borrow());
          lref = l.item(); }
        bridgeSetFusedOpsEnabled(true);
        opt.zeroGrad();
        var o = model.forward(x.borrow(), B);
        var l = crossEntropyLoss(o.borrow(), target.borrow());
        const lf: real = l.item();
        l.backward();
        if s == 1 {
            var gF = gradsOf(model);
            gRel = bridgeRelDiff(gF.handle, gU.handle);
            errGF = bridgeRelDiff(gF.handle, g64!.handle);
            if PerParam then perParam(model, gF.borrow(), gU.borrow(), g64!.borrow());
        }
        opt.step();
        const d = abs(lf - lref);
        if s == 1 { first = lf; rel1 = d / max(abs(lref), 1e-12); errF = abs(lf - l64) / abs(l64); }
        worstAbs = max(worstAbs, d);
        last = lf;
        if Verbose then writeln("    step ", s, "  unfused=", lref, "  fused=", lf, "  |d|=", d,
                                "  rel=", d / max(abs(lref), 1e-12));
    }
    // Pass if the fused gap is within the tolerance or within 3x the largest
    // noise measure (the gap two equally accurate fp32 evaluations can show),
    // and the fused loss is about as close to fp64 as the unfused one.
    const floor1 = 3.0 * max(ctlBn, ctlUlp, errU);
    // The loss falling over the run is reported, not required: it depends on
    // the random draw (identically for both paths); gradients are checked directly.
    const ok = rel1 < max(Tol1, floor1) && worstAbs / first < max(TolTraj, floor1)
               && errF < max(Tol1, 3.0 * max(errU, ctlUlp))
               && errGF < max(TolG, 3.0 * errGU) && !isNan(last);
    writeln("  ", name, ": loss ", first, " -> ", last, "  step1 rel=", rel1,
            "  max|d|/loss1=", worstAbs / first, "  | controls (unfused): cudnn-vs-native-BN rel=",
            ctlBn, "  1-ulp-input rel=", ctlUlp, "  | loss vs fp64: unfused=", errU, " fused=", errF,
            "  | grads: fused-vs-unfused=", gRel, "  vs fp64: unfused=", errGU, " fused=", errGF,
            "   ", if ok then "OK" else "FAIL");
    // fp64 loss at full precision: equal (to fp64 rounding) between runs with
    // -sFuseOps=true and false, which checks that the fused Chapel code paths
    // (transformers: restructured blocks) compute the same function.
    writeln("  L64 ", name, " ", try! "%.16er".format(l64));
    return ok;
}

proc main() {
    writeln("=== fusion e2e (FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast, " TF32=", TF32,
            " FuseResidual=", FuseResidual, " Seed=", Seed,
            " fusedAvailable=", bridgeFusedOpsAvailable(), ") ===");
    Bridge.useGPU();
    bridgeSetTf32(TF32);   // each model below is seeded with Seed
    var pass = true;
    if Only == "" || Only == "ResNet18" { bridgeManualSeed(Seed); var m = new ResNetBasic(2, 2, 2, 2, 10, true, true); const ok = check(m, "ResNet18"); pass = pass && ok; }
    if Only == "" || Only == "ResNet50" { bridgeManualSeed(Seed); var m = new ResNet50(numClasses=10, cifar=true, training=true); const ok = check(m, "ResNet50"); pass = pass && ok; }
    if Only == "" || Only == "VGG11-BN" { bridgeManualSeed(Seed); var m = new VGG("vgg11", 10, 1, 0.0, true, true); const ok = check(m, "VGG11-BN"); pass = pass && ok; }
    if Only == "" || Only == "VGG11-noBN" { bridgeManualSeed(Seed); var m = new VGG("vgg11", 10, 1, 0.0, false, true); const ok = check(m, "VGG11-noBN"); pass = pass && ok; }
    if Only == "" || Only == "GoogLeNet" { bridgeManualSeed(Seed); var m = new GoogLeNet(10, true, 0.0, true); const ok = check(m, "GoogLeNet"); pass = pass && ok; }
    if Only == "" || Only == "DenseNet121" { bridgeManualSeed(Seed); var m = new DenseNet121(10, true, true); const ok = check(m, "DenseNet121"); pass = pass && ok; }
    if Only == "" || Only == "SqueezeNet" { bridgeManualSeed(Seed); var m = new SqueezeNet(10, true, 0.0, true); const ok = check(m, "SqueezeNet"); pass = pass && ok; }
    if Only == "" || Only == "NiN" { bridgeManualSeed(Seed); var m = new NiN(10, true, 0.0, true); const ok = check(m, "NiN"); pass = pass && ok; }
    if Only == "" || Only == "AlexNet" { bridgeManualSeed(Seed);
      var m = new AlexNet(numClasses=10, adaptivePoolSize=6, dropoutP=0.0, training=true);
      const ok = check(m, "AlexNet", 224); pass = pass && ok; }
    // Transformers: pre-LN blocks with fused add+LayerNorm and
    // linear+ReLU. Widths chosen to cover full and partial float4 lanes.
    if Only == "" || Only == "ViT" { bridgeManualSeed(Seed);
      var m = new ViT(32, 4, 3, 96, 4, 2, 192, 10, true); const ok = check(m, "ViT"); pass = pass && ok; }
    if Only == "" || Only == "MLPMixer" { bridgeManualSeed(Seed);
      var m = new MLPMixer(32, 4, 3, 64, 2, 32, 128, 10, true); const ok = check(m, "MLPMixer"); pass = pass && ok; }
    if Only == "" || Only == "GPT" { bridgeManualSeed(Seed);
      var m = new SeqLM(new BridgeGPT(vocabSize=64, dModel=128, nHead=4, numLayers=2, dimFf=256, maxLen=64,
                                      dropoutP=0.0, training=true), 32, 64);
      const ok = check(m, "GPT", seqL=32, vocab=64); pass = pass && ok; }
    if Only == "" || Only == "BERT" { bridgeManualSeed(Seed);
      var m = new SeqLM(new BERT(64, 160, 4, 2, 320, 64, 0.0, true), 32, 64);
      const ok = check(m, "BERT", seqL=32, vocab=64); pass = pass && ok; }
    writeln(if pass then "E2E PASSED" else "E2E FAILED");
    if !pass then exit(1);
}
