// sequence-model smoke test: build a tiny LSTM LM, GRU LM, and GPT decoder on
// the libtorch/cuDNN bridge; verify [B,L,vocab] output shapes and that
// next-token cross-entropy training drives the loss down (autograd flows
// through the cuDNN RNN params and the causal-attention stack).
//
// Defaults to GPU. Override with -sDevice=cpu.

use Bridge;
use BridgeLayers;
use BridgeRNN;
use BridgeLM;
use CTypes;
use List;

config const Device: string = "gpu";
config const B = 4;
config const L = 16;
config const Vocab = 32;
config const Steps = 40;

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

proc countParams(const ref m): int {
    var lst = new list(bridge_tensor_t);
    m.collectParams(lst);
    return lst.size;
}

proc main() {
    writeln("sequence-model smoke test");
    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] device = CUDA:", Bridge.defaultDeviceId() - 1);
    } else {
        writeln("[ChAI] device = CPU");
    }
    var pass = true;
    const BL = B * L;

    var indices = makeIndices(B, L, Vocab);
    var targets = makeTargets(B, L, Vocab);

    // LSTM LM
    writeln("\nLSTM LM (emb=32, hidden=64, layers=2)");
    {
        var model = new BridgeRNNLM(vocabSize=Vocab, embDim=32, hiddenSize=64,
                                    numLayers=2, useGru=false, training=true);
        writeln("LSTM LM params = ", countParams(model));
        var probe = model.forward(indices.borrow(), B);
        const shp = probe.getShape(3);
        writeln("output shape = ", shp);
        const sOk = (shp(0) == B && shp(1) == L && shp(2) == Vocab);

        var params = collectParamsArray(model);
        var opt = new Adam(params, lr=1e-2);
        var first: real(32) = 0; var last: real(32) = 0;
        for s in 1..Steps {
            opt.zeroGrad();
            var logits = model.forward(indices.borrow(), B);
            var flat = reshapeLogits(logits.borrow(), BL, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), targets.borrow());
            loss.backward();
            opt.step();
            const lv = loss.item();
            if s == 1 then first = lv;
            if s == Steps then last = lv;
            if s == 1 || s % 10 == 0 || s == Steps then writeln("  step ", s, "  loss = ", lv);
        }
        const lOk = (last < first);
        writeln("LSTM LM loss ", first, " -> ", last, "  ", if (sOk && lOk) then "OK" else "FAIL");
        pass &&= (sOk && lOk);
    }

    // GRU LM
    writeln("\nGRU LM (emb=32, hidden=64, layers=2)");
    {
        var model = new BridgeRNNLM(vocabSize=Vocab, embDim=32, hiddenSize=64,
                                    numLayers=2, useGru=true, training=true);
        writeln("GRU LM params = ", countParams(model));
        var params = collectParamsArray(model);
        var opt = new Adam(params, lr=1e-2);
        var first: real(32) = 0; var last: real(32) = 0;
        for s in 1..Steps {
            opt.zeroGrad();
            var logits = model.forward(indices.borrow(), B);
            var flat = reshapeLogits(logits.borrow(), BL, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), targets.borrow());
            loss.backward();
            opt.step();
            const lv = loss.item();
            if s == 1 then first = lv;
            if s == Steps then last = lv;
            if s == 1 || s % 10 == 0 || s == Steps then writeln("  step ", s, "  loss = ", lv);
        }
        const lOk = (last < first);
        writeln("GRU LM loss ", first, " -> ", last, "  ", if lOk then "OK" else "FAIL");
        pass &&= lOk;
    }

    // GPT decoder
    writeln("\nGPT (dModel=64, nHead=4, layers=2, dimFf=128)");
    {
        var model = new BridgeGPT(vocabSize=Vocab, dModel=64, nHead=4, numLayers=2,
                                  dimFf=128, maxLen=64, dropoutP=0.0, training=true);
        writeln("GPT params = ", countParams(model));
        var probe = model.forward(indices.borrow(), B, L);
        const shp = probe.getShape(3);
        writeln("output shape = ", shp);
        const sOk = (shp(0) == B && shp(1) == L && shp(2) == Vocab);

        var params = collectParamsArray(model);
        var opt = new Adam(params, lr=1e-3);
        var first: real(32) = 0; var last: real(32) = 0;
        for s in 1..Steps {
            opt.zeroGrad();
            var logits = model.forward(indices.borrow(), B, L);
            var flat = reshapeLogits(logits.borrow(), BL, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), targets.borrow());
            loss.backward();
            opt.step();
            const lv = loss.item();
            if s == 1 then first = lv;
            if s == Steps then last = lv;
            if s == 1 || s % 10 == 0 || s == Steps then writeln("  step ", s, "  loss = ", lv);
        }
        const lOk = (last < first);
        writeln("GPT loss ", first, " -> ", last, "  ", if (sOk && lOk) then "OK" else "FAIL");
        pass &&= (sOk && lOk);
    }

    writeln("\nsequence-model smoke test ", if pass then "PASSED" else "FAILED", "");
    if !pass then exit(1);
}
