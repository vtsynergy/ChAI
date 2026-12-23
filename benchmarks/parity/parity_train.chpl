// Shared-weight loss-parity: ChAI side. Loads the weights/buffers/data dumped
// by parity_pytorch.py (--mode dump) and trains `Steps` steps of plain SGD,
// printing 'step <i> loss <x>'. Run in eval mode (training=false) so dropout is
// off and BatchNorm uses the shared running stats -> deterministic forward,
// matching the PyTorch parity run. CPU/fp32. compare.py checks the curves.

use Bridge;
use BridgeLayers;
use BridgeVision;
use BridgeRNN;
use BridgeLM;
use BridgeIO;
use CTypes;
use List;

config const Model: string = "gpt";
config const Dir: string = "";
config const Steps = 20;
config const Lr: real(64) = 0.05;
config const Device: string = "cpu";

// Vision dims
config const Batch = 4;
config const NumClasses = 10;
config const Cifar = true;
config const AlexPool = 1;
// Sequence dims
config const SeqLen = 16;
config const Vocab = 64;
config const EmbDim = 64;
config const Hidden = 64;
config const NumLayers = 2;
config const NHead = 4;
config const DimFf = 128;
config const MaxLen = 64;

proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}

proc trainGPT() {
    var model = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead,
                              numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen,
                              dropoutP=0.0, training=false);
    loadModelParams(model, Dir);
    var idx = loadInputInt64(Dir);
    var target = loadTargetInt64(Dir);
    var params = collectParamsArray(model);
    var opt = new SGD(params, lr=Lr);
    for s in 1..Steps {
        opt.zeroGrad();
        var logits = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(logits.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward();
        opt.step();
        writeln("step ", s, " loss ", loss.item());
    }
}

proc trainRNN(useGru: bool) {
    var model = new BridgeRNNLM(vocabSize=Vocab, embDim=EmbDim, hiddenSize=Hidden,
                                numLayers=NumLayers, useGru=useGru, training=false);
    loadModelParams(model, Dir);
    var idx = loadInputInt64(Dir);
    var target = loadTargetInt64(Dir);
    var params = collectParamsArray(model);
    var opt = new SGD(params, lr=Lr);
    for s in 1..Steps {
        opt.zeroGrad();
        var logits = model.forward(idx.borrow(), Batch);
        var flat = reshape2(logits.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward();
        opt.step();
        writeln("step ", s, " loss ", loss.item());
    }
}

proc trainResNet() {
    var model = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=false);
    model.setTraining(false); // propagate eval mode to all BatchNorm layers
    loadModelParams(model, Dir);
    loadModelBuffers(model, Dir);
    var x = loadInputFloat(Dir);
    var target = loadTargetInt64(Dir);
    var params = collectParamsArray(model);
    var opt = new SGD(params, lr=Lr);
    for s in 1..Steps {
        opt.zeroGrad();
        var logits = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(logits.borrow(), target.borrow());
        loss.backward();
        opt.step();
        writeln("step ", s, " loss ", loss.item());
    }
}

proc trainAlexNet() {
    var model = new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool,
                            dropoutP=0.0, training=false);
    loadModelParams(model, Dir);
    var x = loadInputFloat(Dir);
    var target = loadTargetInt64(Dir);
    var params = collectParamsArray(model);
    var opt = new SGD(params, lr=Lr);
    for s in 1..Steps {
        opt.zeroGrad();
        var logits = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(logits.borrow(), target.borrow());
        loss.backward();
        opt.step();
        writeln("step ", s, " loss ", loss.item());
    }
}

proc main() {
    if Dir == "" then halt("set -sDir=<dump dir>");
    if Device == "gpu" then Bridge.useGPU();
    select Model {
        when "gpt" do trainGPT();
        when "lstm" do trainRNN(false);
        when "gru" do trainRNN(true);
        when "resnet50" do trainResNet();
        when "alexnet" do trainAlexNet();
        otherwise do halt("unknown Model: " + Model);
    }
}
