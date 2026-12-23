// Fused Adam smoke test: checks the fused (multi-tensor) Adam.
//
// bridge_fused_adam_* calls at::_fused_adam_, the CUDA kernel behind
// torch.optim.Adam(fused=True). The test trains one small GPT twice from the
// same initialization (snapshot with bridge_clone, restore with
// bridge_copy_into), once with ChAI's per-tensor torch::optim::Adam and once
// fused, and requires the two loss curves to agree within Tol. The per-tensor
// path is checked against PyTorch by the parity tests, so agreement here also
// ties the fused path to PyTorch's fused Adam.
//
// Defaults to GPU (fused Adam is a CUDA path). Override with -sDevice=cpu.

use Bridge;
use BridgeLayers;
use BridgeLM;
use CTypes;
use List;

config const Device: string = "gpu";
config const B = 4;
config const L = 16;
config const Vocab = 32;
config const Steps = 40;
config const Tol = 1.0e-2; // max |loss_pertensor - loss_fused| allowed

proc makeIndices(B: int, L: int, vocab: int): owned BridgeTensor {
    var idx: [0..#(B * L)] int(64);
    for i in 0..#(B * L) do idx[i] = ((i * 7 + 3) % vocab): int(64);
    var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sizes), 2: uint(32)));
}
proc makeTargets(B: int, L: int, vocab: int): owned BridgeTensor {
    var t: [0..#(B * L)] int(64);
    for i in 0..#(B * L) do t[i] = ((i * 5 + 1) % vocab): int(64);
    var sizes: [0..#1] uint(32) = [(B * L): uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(t): c_ptr(int(64)), c_ptrTo(sizes), 1: uint(32)));
}
proc reshapeLogits(const ref logits: borrowed BridgeTensor, BL: int, V: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [BL: int(64), V: int(64)];
    return new BridgeTensor(bridgeReshape(logits.handle, c_ptrTo(sizes), 2: uint(32)));
}

proc main() {
    writeln("fused Adam smoke test");
    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] device = CUDA:", Bridge.defaultDeviceId() - 1);
    } else {
        writeln("[ChAI] device = CPU");
    }
    const BL = B * L;
    var indices = makeIndices(B, L, Vocab);
    var targets = makeTargets(B, L, Vocab);

    var model = new BridgeGPT(vocabSize=Vocab, dModel=64, nHead=4, numLayers=2,
                              dimFf=128, maxLen=64, dropoutP=0.0, training=true);
    var params = collectParamsArray(model);
    writeln("GPT params = ", params.size);

    // Snapshot the initial weights so both optimizers start identically.
    var snaps: [params.domain] bridge_tensor_t;
    for i in params.domain do snaps[i] = bridgeClone(params[i]);

    var lossPer: [1..Steps] real(64);
    var lossFus: [1..Steps] real(64);

    // Run 1: per-tensor Adam
    {
        var opt = new Adam(params, lr=1e-3);
        for s in 1..Steps {
            opt.zeroGrad();
            var logits = model.forward(indices.borrow(), B, L);
            var flat = reshapeLogits(logits.borrow(), BL, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), targets.borrow());
            loss.backward(); opt.step();
            lossPer[s] = loss.item();
        }
    }

    // Restore the exact initial weights.
    for i in params.domain do bridgeCopyInto(params[i], snaps[i]);

    // Run 2: fused Adam
    {
        var opt = new FusedAdam(params, lr=1e-3);
        for s in 1..Steps {
            opt.zeroGrad();
            var logits = model.forward(indices.borrow(), B, L);
            var flat = reshapeLogits(logits.borrow(), BL, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), targets.borrow());
            loss.backward(); opt.step();
            lossFus[s] = loss.item();
        }
    }

    // Compare.
    var maxDiff: real(64) = 0;
    writeln("\n  step    pertensor      fused        |diff|");
    for s in 1..Steps {
        const d = abs(lossPer[s] - lossFus[s]);
        if d > maxDiff then maxDiff = d;
        if s == 1 || s % 10 == 0 || s == Steps then
            writeln("  ", s, "    ", lossPer[s], "    ", lossFus[s], "    ", d);
    }
    const decreased = (lossPer[Steps] < lossPer[1]) && (lossFus[Steps] < lossFus[1]);
    const matched = (maxDiff <= Tol);
    writeln("\nper-tensor loss ", lossPer[1], " -> ", lossPer[Steps]);
    writeln("fused      loss ", lossFus[1], " -> ", lossFus[Steps]);
    writeln("max |diff| over ", Steps, " steps = ", maxDiff, "  (tol ", Tol, ")");
    const pass = decreased && matched;
    writeln("\nfused Adam smoke test ",
            if pass then "PASSED" else "FAILED", "");
    if !pass then exit(1);
}
