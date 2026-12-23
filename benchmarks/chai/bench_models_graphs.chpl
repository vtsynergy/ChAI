// ChAI CUDA-Graphs benchmark for all zoo models. Captures the full training
// step (fwd+bwd+Adam) into a CUDA graph after warmup and replays it for timing,
// the counterpart of PyTorch torch.compile(reduce-overhead).
// AdamMode=fused matches PyTorch fused Adam.
// Some models may fail to capture (graph capture surfaces that as a crash or timeout).
// Inputs are synthetic and fixed. Prints the "... (CUDA Graphs) mean=.. us" line.

use BridgeLayers;
use BridgeVision;
use BridgeZoo;
use BridgeDenseNet;
use BridgeSqueezeNet;
use BridgeGoogLeNet;
use BridgeNiN;
use BridgeMLP;
use BridgeViT;
use BridgeMLPMixer;
use BridgeBERT;
use BridgeRNN;
use BridgeLM;
use CTypes;
use Time;
use Math;
use Sort;
use IO;

config const Model = "resnet50";
config const Device = "gpu";
config const NumIters = 40;
config const WarmupIters = 20;
config const AdamMode = "fused";        // "pertensor" | "fused"
config const ProfileRange = false;      // wrap the timed replays in cudaProfilerStart/Stop
// vision
config const Batch = 128;
config const ImgH = 32;
config const ImgW = 32;
config const NumClasses = 10;
config const Cifar = true;
config const AlexPool = 6;
config const VggPool = 7;
config const VggBN = true;
// sequence
config const SeqLen = 256;
config const Vocab = 512;
config const EmbDim = 512;
config const Hidden = 1024;
config const NumLayers = 8;
config const NHead = 8;
config const DimFf = 2048;
config const MaxLen = 512;

proc randnInput(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}
// NCHW image batch, stored NHWC when -sChannelsLast=true. Matches PyTorch's
// x.to(memory_format=torch.channels_last) and runs once, outside timing.
proc visionInput(B: int, C: int, H: int, W: int): owned BridgeTensor {
    var x = randnInput((B, C, H, W));
    if ChannelsLast then return new BridgeTensor(bridgeToChannelsLast(x.handle));
    return x;
}

proc randLabels(n: int, numClasses: int): owned BridgeTensor {
    var labels: [0..#n] int(64);
    for i in 0..#n do labels[i] = (i % numClasses): int(64);
    var sizes: [0..#1] uint(32) = [n: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(labels): c_ptr(int(64)), c_ptrTo(sizes), 1: uint(32)));
}
proc randIndices(B: int, L: int, vocab: int): owned BridgeTensor {
    var idx: [0..#(B * L)] int(64);
    for i in 0..#(B * L) do idx[i] = (i % vocab): int(64);
    var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sizes), 2: uint(32)));
}
proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}
proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

proc makeOptimizer(const ref params: [] bridge_tensor_t, lr: real(64)): owned BridgeOptimizer {
    select AdamMode {
        when "fused"     do return new FusedAdam(params, lr=lr): owned BridgeOptimizer;
        when "pertensor" do return new Adam(params, lr=lr): owned BridgeOptimizer;
        otherwise do halt("unknown AdamMode: " + AdamMode);
    }
}

proc reportReplay(name: string, ref times: [] real(64), units: int, unitLabel: string) {
    const n = times.size;
    sort(times);
    const mn = (+ reduce times) / n;
    var sq: real(64) = 0; for t in times do sq += (t - mn) ** 2;
    writeln(name, " training step (fwd+bwd+opt) (CUDA Graphs) mean=", fmt(mn),
            " us  std=", fmt(sqrt(sq / n)), " us  p50=", fmt(times[n/2]),
            " us  p95=", fmt(times[(n*95)/100]), " us");
    writeln(name, "-graphs throughput: train=", fmt(units: real(64) * 1.0e6 / mn), " ", unitLabel);
}

// Generic vision capture/replay: any model with forward(x, B) -> [B, classes].
proc visionGraphs(ref model, name: string, classes: int) {
    var x = visionInput(Batch, 3, ImgH, ImgW);
    var target = randLabels(Batch, classes);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    proc stepOnce() {
        opt.zeroGrad();
        var o = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(o.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    writeln("params=", params.size, "  Warming up (", WarmupIters, ")...");
    for w in 1..WarmupIters do stepOnce();
    Bridge.cudaSync();
    var graph = new owned Bridge.CudaGraph();
    writeln("Capturing ", name, " step...");
    graph.captureBegin(); stepOnce(); graph.captureEnd(); Bridge.cudaSync();
    writeln("Capture complete.");
    var times: [0..#NumIters] real(64);
    if ProfileRange then bridgeCudaProfilerStart();
    for i in 0..#NumIters { Bridge.cudaSync(); var sw = new stopwatch(); sw.start(); graph.replay(); Bridge.cudaSync(); sw.stop(); times[i] = sw.elapsed()*1.0e6; }
    if ProfileRange then bridgeCudaProfilerStop();
    reportReplay(name, times, Batch, "img/s");
}

// Generic sequence capture/replay: model with forward(idx, B, L) -> [B, L, Vocab].
proc seqGraphsBL(ref model, name: string) {
    var idx = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    proc stepOnce() {
        opt.zeroGrad();
        var o = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    writeln("params=", params.size, "  Warming up (", WarmupIters, ")...");
    for w in 1..WarmupIters do stepOnce();
    Bridge.cudaSync();
    var graph = new owned Bridge.CudaGraph();
    writeln("Capturing ", name, " step...");
    graph.captureBegin(); stepOnce(); graph.captureEnd(); Bridge.cudaSync();
    writeln("Capture complete.");
    var times: [0..#NumIters] real(64);
    if ProfileRange then bridgeCudaProfilerStart();
    for i in 0..#NumIters { Bridge.cudaSync(); var sw = new stopwatch(); sw.start(); graph.replay(); Bridge.cudaSync(); sw.stop(); times[i] = sw.elapsed()*1.0e6; }
    if ProfileRange then bridgeCudaProfilerStop();
    reportReplay(name, times, Batch * SeqLen, "tok/s");
}

// RNN (forward(idx, B) -> [B, L, Vocab]).
proc rnnGraphs(useGru: bool) {
    const nm = if useGru then "GRU" else "LSTM";
    var model = new BridgeRNNLM(vocabSize=Vocab, embDim=EmbDim, hiddenSize=Hidden, numLayers=NumLayers, useGru=useGru, training=true);
    var idx = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    proc stepOnce() {
        opt.zeroGrad();
        var o = model.forward(idx.borrow(), Batch);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    writeln("params=", params.size, "  Warming up (", WarmupIters, ")...");
    for w in 1..WarmupIters do stepOnce();
    Bridge.cudaSync();
    var graph = new owned Bridge.CudaGraph();
    writeln("Capturing ", nm, " step...");
    graph.captureBegin(); stepOnce(); graph.captureEnd(); Bridge.cudaSync();
    writeln("Capture complete.");
    var times: [0..#NumIters] real(64);
    for i in 0..#NumIters { Bridge.cudaSync(); var sw = new stopwatch(); sw.start(); graph.replay(); Bridge.cudaSync(); sw.stop(); times[i] = sw.elapsed()*1.0e6; }
    reportReplay(nm, times, Batch * SeqLen, "tok/s");
}

// Per-model construct-and-capture wrappers.
proc gResNet50()  { var m = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=true); visionGraphs(m, "ResNet50", NumClasses); }
proc gAlexNet()   { var m = new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool, dropoutP=0.0, training=true); visionGraphs(m, "AlexNet", NumClasses); }
proc gVgg(v: string) { var m = new VGG(v, NumClasses, VggPool, 0.0, VggBN, true); visionGraphs(m, v, NumClasses); }
proc gResNetBasic(n1:int,n2:int,n3:int,n4:int,nm:string) { var m = new ResNetBasic(n1,n2,n3,n4,NumClasses,Cifar,true); visionGraphs(m, nm, NumClasses); }
proc gResNetBottleneck(n1:int,n2:int,n3:int,n4:int,nm:string) { var m = new ResNetBottleneck(n1,n2,n3,n4,NumClasses,Cifar,true); visionGraphs(m, nm, NumClasses); }
proc gLeNet5()    { var m = new LeNet5(NumClasses, 3, true); visionGraphs(m, "LeNet5", NumClasses); }
proc gDenseNet()  { var m = new DenseNet121(NumClasses, Cifar, true); visionGraphs(m, "DenseNet121", NumClasses); }
proc gSqueeze()   { var m = new SqueezeNet(NumClasses, Cifar, 0.0, true); visionGraphs(m, "SqueezeNet", NumClasses); }
proc gGoogLeNet() { var m = new GoogLeNet(NumClasses, Cifar, 0.0, true); visionGraphs(m, "GoogLeNet", NumClasses); }
proc gNiN()       { var m = new NiN(NumClasses, Cifar, 0.0, true); visionGraphs(m, "NiN", NumClasses); }
proc gMLP()       { const inDim = 3 * ImgH * ImgW; var m = new MLP(inDim, 512, NumClasses, true); visionGraphs(m, "MLP", NumClasses); }
proc gViT()       { var m = new ViT(ImgH, 4, 3, EmbDim, NHead, NumLayers, DimFf, NumClasses, true); visionGraphs(m, "ViT", NumClasses); }
proc gMLPMixer()  { var m = new MLPMixer(ImgH, 4, 3, EmbDim, NumLayers, 128, DimFf, NumClasses, true); visionGraphs(m, "MLPMixer", NumClasses); }
proc gGPT()       { var m = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead, numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen, dropoutP=0.0, training=true); seqGraphsBL(m, "GPT"); }
proc gBERT()      { var m = new BERT(Vocab, EmbDim, NHead, NumLayers, DimFf, MaxLen, 0.0, true); seqGraphsBL(m, "BERT"); }

proc main() {
    writeln("=== ChAI CUDA-Graphs benchmark: ", Model, " (AdamMode=", AdamMode, " FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast, ") ===");
    if Device != "gpu" { writeln("FAIL: need -sDevice=gpu"); exit(1); }
    Bridge.useGPU();
    select Model {
        when "resnet50"  do gResNet50();
        when "alexnet"   do gAlexNet();
        when "lstm"      do rnnGraphs(false);
        when "gru"       do rnnGraphs(true);
        when "gpt"       do gGPT();
        when "vgg11"     do gVgg("vgg11");
        when "vgg13"     do gVgg("vgg13");
        when "vgg16"     do gVgg("vgg16");
        when "vgg19"     do gVgg("vgg19");
        when "resnet18"  do gResNetBasic(2,2,2,2,"ResNet18");
        when "resnet34"  do gResNetBasic(3,4,6,3,"ResNet34");
        when "resnet101" do gResNetBottleneck(3,4,23,3,"ResNet101");
        when "resnet152" do gResNetBottleneck(3,8,36,3,"ResNet152");
        when "lenet5"    do gLeNet5();
        when "densenet121" do gDenseNet();
        when "squeezenet"  do gSqueeze();
        when "googlenet"   do gGoogLeNet();
        when "nin"         do gNiN();
        when "mlp"         do gMLP();
        when "vit"         do gViT();
        when "mlpmixer"    do gMLPMixer();
        when "bert"        do gBERT();
        otherwise do halt("unknown Model: " + Model);
    }
}
