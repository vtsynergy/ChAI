// Training-curve parity: ChAI side.
//
// Loads the shared initial weights and the fixed batch stream dumped by
// tcparity_pytorch.py (--mode dump), then trains `Steps` steps on GPU (or CPU)
// with matched Adam (or SGD). It cycles through the K batches in the order
// PyTorch uses (batch = (step-1) % K). Runs in eval mode so dropout is off
// (neither GPT nor AlexNet has BatchNorm), so the two sides differ only in the
// arithmetic. Prints 'step <i> loss <x>' for comparison with the PyTorch curve.

use Bridge;
use BridgeLayers;
use BridgeVision;
use BridgeRNN;
use BridgeLM;
use BridgeIO;
use CTypes;
use List;
use IO;

config const Model: string = "gpt";
config const Dir: string = "";
config const Steps = 3000;
config const Lr: real(64) = 1.0e-3;
config const Device: string = "gpu";
config const Opt: string = "adam"; // adam | sgd
config const NumBatches = 64;
config const LogEvery = 1;

// Vision dims
config const Batch = 8;
config const NumClasses = 10;
config const Cifar = true;
config const AlexPool = 1;
config const ImgH = 32;
config const ImgW = 32;
// Sequence dims
config const SeqLen = 32;
config const Vocab = 128;
config const EmbDim = 128;
config const Hidden = 128;
config const NumLayers = 2;
config const NHead = 4;
config const DimFf = 256;
config const MaxLen = 64;

proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}

proc makeOpt(const ref params: [] bridge_tensor_t): owned BridgeOptimizer {
    if Opt == "sgd" then
        return new SGD(params, lr=Lr): owned BridgeOptimizer;
    return new Adam(params, lr=Lr): owned BridgeOptimizer; // betas/eps/wd defaults == PyTorch
}

proc logStep(s: int, loss) {
    if s % LogEvery == 0 || s == 1 {
        writeln("step ", s, " loss ", loss);
        try! stdout.flush();
    }
}

// batch-stream loaders (identical files both sides read)
proc loadIntBatches(prefix: string, const ref dims: [] int): list(owned BridgeTensor) {
    var lst: list(owned BridgeTensor);
    for k in 0..#NumBatches do
        lst.pushBack(loadInt64Bin(Dir + "/" + prefix + "_" + k:string + ".bin", dims));
    return lst;
}
proc loadFloatBatches(prefix: string, const ref dims: [] int): list(owned BridgeTensor) {
    var lst: list(owned BridgeTensor);
    for k in 0..#NumBatches do
        lst.pushBack(loadTensorBin(Dir + "/" + prefix + "_" + k:string + ".bin", dims, false));
    return lst;
}

proc trainSeqLM(model, param isRNN: bool) {
    loadModelParams(model, Dir);
    var xdims = [Batch, SeqLen];
    var ydims = [Batch * SeqLen];
    var xs = loadIntBatches("xb", xdims);
    var ys = loadIntBatches("yb", ydims);
    var params = collectParamsArray(model);
    var opt = makeOpt(params);
    for s in 1..Steps {
        const k = (s - 1) % NumBatches;
        opt.zeroGrad();
        var logits = if isRNN then model.forward(xs[k].borrow(), Batch)
                              else model.forward(xs[k].borrow(), Batch, SeqLen);
        var flat = reshape2(logits.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), ys[k].borrow());
        loss.backward();
        opt.step();
        logStep(s, loss.item());
    }
}

proc trainVision(model, param hasBuffers: bool) {
    loadModelParams(model, Dir);
    if hasBuffers then loadModelBuffers(model, Dir); // AlexNet has no BN buffers (empty manifest)
    var xdims = [Batch, 3, ImgH, ImgW];
    var ydims = [Batch];
    var xs = loadFloatBatches("xb", xdims);
    var ys = loadIntBatches("yb", ydims);
    var params = collectParamsArray(model);
    var opt = makeOpt(params);
    for s in 1..Steps {
        const k = (s - 1) % NumBatches;
        opt.zeroGrad();
        var logits = model.forward(xs[k].borrow(), Batch);
        var loss = crossEntropyLoss(logits.borrow(), ys[k].borrow());
        loss.backward();
        opt.step();
        logStep(s, loss.item());
    }
}

proc main() {
    if Dir == "" then halt("set -sDir=<dump dir>");
    if Device == "gpu" then Bridge.useGPU();
    select Model {
        when "gpt" {
            var m = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead,
                                  numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen,
                                  dropoutP=0.0, training=false);
            trainSeqLM(m, false);
        }
        when "lstm" {
            var m = new BridgeRNNLM(vocabSize=Vocab, embDim=EmbDim, hiddenSize=Hidden,
                                    numLayers=NumLayers, useGru=false, training=false);
            trainSeqLM(m, true);
        }
        when "gru" {
            var m = new BridgeRNNLM(vocabSize=Vocab, embDim=EmbDim, hiddenSize=Hidden,
                                    numLayers=NumLayers, useGru=true, training=false);
            trainSeqLM(m, true);
        }
        when "alexnet" {
            var m = new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool,
                                dropoutP=0.0, training=false);
            trainVision(m, false);
        }
        when "resnet50" {
            var m = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=false);
            m.setTraining(false);
            trainVision(m, true);
        }
        otherwise do halt("unknown Model: " + Model);
    }
}
