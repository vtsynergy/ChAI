// ChAI multi-model training/inference benchmark. -sModel picks the model (the
// list is in main). Mirrors benchmarks/pytorch/bench_models.py. Prints
//   "<label> mean=.. us  std=.. us  p50=.. us  p95=.. us"
// lines that benchmarks/summarize.py parses, plus a throughput line (img/s or tok/s).
//
// Timing loops are inlined per model (Chapel first-class procs cannot capture
// outer variables, so a shared closure-based timer is not possible).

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
use List;
use IO;

config const Model: string = "resnet50";
config const Device: string = "cpu";          // "cpu" | "gpu"
config const NumIters = 50;
config const WarmupIters = 10;
config const AdamMode: string = "pertensor";  // "pertensor" (torch::optim::Adam) | "fused" (at::_fused_adam_)

// Vision configs
config const Batch = 32;
config const ImgH = 32;
config const ImgW = 32;
config const NumClasses = 10;
config const Cifar = true;                     // ResNet stem variant
config const AlexPool = 6;                     // AlexNet adaptive-pool size
config const VggPool = 7;                      // VGG adaptive-pool size
config const VggBN = true;                     // VGG batch-norm

// Sequence configs
config const SeqLen = 128;
config const Vocab = 256;
config const EmbDim = 256;                     // RNN embedding / GPT dModel
config const Hidden = 512;                     // RNN hidden
config const NumLayers = 2;
config const NHead = 8;
config const DimFf = 1024;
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
proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

// Pick the optimizer at runtime so the same harness benchmarks ChAI's
// per-tensor Adam against the fused multi-tensor path.
proc makeOptimizer(const ref params: [] bridge_tensor_t, lr: real(64)): owned BridgeOptimizer {
    select AdamMode {
        when "fused"     do return new FusedAdam(params, lr=lr): owned BridgeOptimizer;
        when "pertensor" do return new Adam(params, lr=lr): owned BridgeOptimizer;
        otherwise do halt("unknown AdamMode: " + AdamMode);
    }
}

proc reportTimes(lbl: string, ref times: [] real(64)): real(64) {
    const n = times.size;
    sort(times);
    const mean = (+ reduce times) / n;
    var sq: real(64) = 0; for t in times do sq += (t - mean) ** 2;
    writeln(lbl, " mean=", fmt(mean), " us  std=", fmt(sqrt(sq / n)),
            " us  p50=", fmt(times[n / 2]), " us  p95=", fmt(times[(n * 95) / 100]), " us");
    return mean;
}
proc reportAll(name: string, ref fwdTimes: [] real(64), ref stepTimes: [] real(64),
               throughputUnits: int, unitLabel: string) {
    const fMean = reportTimes(name + " forward only", fwdTimes);
    const sMean = reportTimes(name + " training step (fwd+bwd+opt)", stepTimes);
    writeln(name, " throughput: train=", fmt(throughputUnits: real(64) * 1.0e6 / sMean),
            " ", unitLabel, "  fwd=", fmt(throughputUnits: real(64) * 1.0e6 / fMean), " ", unitLabel);
}

proc runResNet50() {
    var model = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=true);
    var x = visionInput(Batch, 3, ImgH, ImgW);
    var target = randLabels(Batch, NumClasses);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad();
        var o = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(o.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(x.borrow(), Batch); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(x.borrow(), Batch);
          var loss = crossEntropyLoss(o.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll("ResNet50", fwdTimes, stepTimes, Batch, "img/s");
}

proc runAlexNet() {
    var model = new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool,
                            dropoutP=0.5, training=true);
    var x = visionInput(Batch, 3, ImgH, ImgW);
    var target = randLabels(Batch, NumClasses);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad(); var o = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(o.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(x.borrow(), Batch); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(x.borrow(), Batch);
          var loss = crossEntropyLoss(o.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll("AlexNet", fwdTimes, stepTimes, Batch, "img/s");
}

proc runRNN(useGru: bool) {
    const nm = if useGru then "GRU" else "LSTM";
    var model = new BridgeRNNLM(vocabSize=Vocab, embDim=EmbDim, hiddenSize=Hidden,
                                numLayers=NumLayers, useGru=useGru, training=true);
    var idx = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(idx.borrow(), Batch); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch);
          var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
          var loss = crossEntropyLoss(flat.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll(nm, fwdTimes, stepTimes, Batch * SeqLen, "tok/s");
}

proc runGPT() {
    var model = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead,
                              numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen,
                              dropoutP=0.0, training=true);
    var idx = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(idx.borrow(), Batch, SeqLen); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch, SeqLen);
          var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
          var loss = crossEntropyLoss(flat.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll("GPT", fwdTimes, stepTimes, Batch * SeqLen, "tok/s");
}

// Generic vision runner (any model with forward(x, B) producing [B, classes]).
proc runVision(ref model, name: string, inCh: int, H: int, W: int, classes: int) {
    var x = visionInput(Batch, inCh, H, W);
    var target = randLabels(Batch, classes);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad(); var o = model.forward(x.borrow(), Batch);
        var loss = crossEntropyLoss(o.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(x.borrow(), Batch); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(x.borrow(), Batch);
          var loss = crossEntropyLoss(o.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll(name, fwdTimes, stepTimes, Batch, "img/s");
}

// Generic sequence-LM runner (any model with forward(idx, B, L) -> [B,L,Vocab]).
proc runSeqLM(ref model, name: string) {
    var idx = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt = makeOptimizer(params, 1.0e-3);
    writeln("params=", params.size);
    for wi in 1..WarmupIters {
        opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch, SeqLen);
        var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
    }
    Bridge.cudaSync();
    var fwdTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { var o = model.forward(idx.borrow(), Batch, SeqLen); }
        Bridge.cudaSync(); sw.stop(); fwdTimes[i] = sw.elapsed() * 1.0e6;
    }
    var stepTimes: [0..#NumIters] real(64);
    for i in 0..#NumIters {
        Bridge.cudaSync(); var sw = new stopwatch(); sw.start();
        { opt.zeroGrad(); var o = model.forward(idx.borrow(), Batch, SeqLen);
          var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
          var loss = crossEntropyLoss(flat.borrow(), target.borrow());
          loss.backward(); opt.step(); }
        Bridge.cudaSync(); sw.stop(); stepTimes[i] = sw.elapsed() * 1.0e6;
    }
    reportAll(name, fwdTimes, stepTimes, Batch * SeqLen, "tok/s");
}

proc runVgg(variant: string) {
    var model = new VGG(variant, NumClasses, VggPool, 0.5, VggBN, true);
    runVision(model, variant, 3, ImgH, ImgW, NumClasses);
}
proc runResNetBasic(n1: int, n2: int, n3: int, n4: int, name: string) {
    var model = new ResNetBasic(n1, n2, n3, n4, NumClasses, Cifar, true);
    runVision(model, name, 3, ImgH, ImgW, NumClasses);
}
proc runResNetBottleneck(n1: int, n2: int, n3: int, n4: int, name: string) {
    var model = new ResNetBottleneck(n1, n2, n3, n4, NumClasses, Cifar, true);
    runVision(model, name, 3, ImgH, ImgW, NumClasses);
}
proc runLeNet5() {
    var model = new LeNet5(NumClasses, 3, true);
    runVision(model, "LeNet5", 3, ImgH, ImgW, NumClasses);
}
proc runDenseNet121() {
    var model = new DenseNet121(NumClasses, Cifar, true);
    runVision(model, "DenseNet121", 3, ImgH, ImgW, NumClasses);
}
proc runSqueezeNet() {
    var model = new SqueezeNet(NumClasses, Cifar, 0.5, true);
    runVision(model, "SqueezeNet", 3, ImgH, ImgW, NumClasses);
}
proc runGoogLeNet() {
    var model = new GoogLeNet(NumClasses, Cifar, 0.4, true);
    runVision(model, "GoogLeNet", 3, ImgH, ImgW, NumClasses);
}
proc runNiN() {
    var model = new NiN(NumClasses, Cifar, 0.5, true);
    runVision(model, "NiN", 3, ImgH, ImgW, NumClasses);
}
proc runMLP() {
    const inDim = 3 * ImgH * ImgW;
    var model = new MLP(inDim, 512, NumClasses, true);
    runVision(model, "MLP", 3, ImgH, ImgW, NumClasses);
}
proc runViT() {
    var model = new ViT(ImgH, 4, 3, EmbDim, NHead, NumLayers, DimFf, NumClasses, true);
    runVision(model, "ViT", 3, ImgH, ImgW, NumClasses);
}
proc runMLPMixer() {
    var model = new MLPMixer(ImgH, 4, 3, EmbDim, NumLayers, 128, DimFf, NumClasses, true);
    runVision(model, "MLPMixer", 3, ImgH, ImgW, NumClasses);
}
proc runBERT() {
    var model = new BERT(Vocab, EmbDim, NHead, NumLayers, DimFf, MaxLen, 0.0, true);
    runSeqLM(model, "BERT");
}

proc main() {
    writeln("=== ChAI multi-model benchmark: ", Model, " (FuseOps=", FuseOps, " ChannelsLast=", ChannelsLast, ") ===");
    writeln("device=", Device, " warmup=", WarmupIters, " timed=", NumIters);
    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] CUDA:0 defaultDeviceId=", Bridge.defaultDeviceId());
    }
    select Model {
        when "resnet50" do runResNet50();
        when "alexnet"  do runAlexNet();
        when "lstm"     do runRNN(false);
        when "gru"      do runRNN(true);
        when "gpt"      do runGPT();
        when "vgg11"    do runVgg("vgg11");
        when "vgg13"    do runVgg("vgg13");
        when "vgg16"    do runVgg("vgg16");
        when "vgg19"    do runVgg("vgg19");
        when "resnet18"  do runResNetBasic(2, 2, 2, 2, "ResNet18");
        when "resnet34"  do runResNetBasic(3, 4, 6, 3, "ResNet34");
        when "resnet101" do runResNetBottleneck(3, 4, 23, 3, "ResNet101");
        when "resnet152" do runResNetBottleneck(3, 8, 36, 3, "ResNet152");
        when "lenet5"   do runLeNet5();
        when "densenet121" do runDenseNet121();
        when "squeezenet"  do runSqueezeNet();
        when "googlenet"   do runGoogLeNet();
        when "nin"         do runNiN();
        when "mlp"         do runMLP();
        when "vit"         do runViT();
        when "mlpmixer"    do runMLPMixer();
        when "bert"        do runBERT();
        otherwise do halt("unknown Model: " + Model);
    }
}
