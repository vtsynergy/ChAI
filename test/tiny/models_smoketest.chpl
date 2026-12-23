// models smoke test: build each model on the libtorch bridge, check the
// output shape is [B, classes], and that a few Adam steps drive the loss down
// (autograd flows through the whole stack). CIFAR-sized 3x32x32 input.
// Defaults to GPU. Override with -sDevice=cpu.

use Bridge;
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
use CTypes;
use List;

config const Device: string = "gpu";
config const B = 8;

proc randnInput(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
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
    for i in 0..#(B * L) do idx[i] = ((i * 7 + 3) % vocab): int(64);
    var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sizes), 2: uint(32)));
}
proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}

// Sequence-LM smoke: model.forward(idx, B, L) -> [B, L, vocab].
proc checkSeq(ref model, name: string, L: int, vocab: int, steps: int): bool {
    var idx = randIndices(B, L, vocab);
    var target = randLabels(B * L, vocab);
    var probe = model.forward(idx.borrow(), B, L);
    const shp = probe.getShape(3);
    const sOk = (shp(0) == B && shp(1) == L && shp(2) == vocab);
    var params = collectParamsArray(model);
    var opt = new Adam(params, lr=1e-3);
    var first: real(32) = 0; var last: real(32) = 0;
    for s in 1..steps {
        opt.zeroGrad();
        var o = model.forward(idx.borrow(), B, L);
        var flat = reshape2(o.borrow(), B * L, vocab);
        var loss = crossEntropyLoss(flat.borrow(), target.borrow());
        loss.backward(); opt.step();
        const lv = loss.item();
        if s == 1 then first = lv;
        if s == steps then last = lv;
    }
    const lOk = last < first;
    writeln("  ", name, "  params=", params.size, "  out=", shp,
            "  loss ", first, " -> ", last, "   ", if (sOk && lOk) then "OK" else "FAIL");
    return sOk && lOk;
}

proc checkVision(ref model, name: string, inCh: int, H: int, W: int,
                 classes: int, steps: int): bool {
    var x = randnInput((B, inCh, H, W));
    var target = randLabels(B, classes);
    var probe = model.forward(x.borrow(), B);
    const shp = probe.getShape(2);
    const sOk = (shp(0) == B && shp(1) == classes);
    var params = collectParamsArray(model);
    var opt = new Adam(params, lr=1e-3);
    var first: real(32) = 0; var last: real(32) = 0;
    for s in 1..steps {
        opt.zeroGrad();
        var o = model.forward(x.borrow(), B);
        var loss = crossEntropyLoss(o.borrow(), target.borrow());
        loss.backward(); opt.step();
        const lv = loss.item();
        if s == 1 then first = lv;
        if s == steps then last = lv;
    }
    const lOk = last < first;
    writeln("  ", name, "  params=", params.size, "  out=", shp,
            "  loss ", first, " -> ", last, "   ", if (sOk && lOk) then "OK" else "FAIL");
    return sOk && lOk;
}

proc main() {
    writeln("models smoke test");
    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] device = CUDA:", Bridge.defaultDeviceId() - 1);
    } else {
        writeln("[ChAI] device = CPU");
    }
    var pass = true;

    { var m = new VGG("vgg11", 10, 1, 0.5, true, true);
      pass &&= checkVision(m, "VGG11", 3, 32, 32, 10, 15); }
    { var m = new VGG("vgg16", 10, 1, 0.5, true, true);
      pass &&= checkVision(m, "VGG16", 3, 32, 32, 10, 15); }
    { var m = new VGG("vgg19", 10, 1, 0.5, true, true);
      pass &&= checkVision(m, "VGG19", 3, 32, 32, 10, 15); }
    { var m = new VGG("vgg16", 10, 1, 0.5, false, true);
      pass &&= checkVision(m, "VGG16(noBN)", 3, 32, 32, 10, 15); }
    { var m = new ResNetBasic(2, 2, 2, 2, 10, true, true);
      pass &&= checkVision(m, "ResNet18", 3, 32, 32, 10, 15); }
    { var m = new ResNetBasic(3, 4, 6, 3, 10, true, true);
      pass &&= checkVision(m, "ResNet34", 3, 32, 32, 10, 15); }
    { var m = new ResNetBottleneck(3, 4, 23, 3, 10, true, true);
      pass &&= checkVision(m, "ResNet101", 3, 32, 32, 10, 12); }
    { var m = new ResNetBottleneck(3, 8, 36, 3, 10, true, true);
      pass &&= checkVision(m, "ResNet152", 3, 32, 32, 10, 10); }
    { var m = new LeNet5(10, 3, true);
      pass &&= checkVision(m, "LeNet5", 3, 32, 32, 10, 15); }
    { var m = new DenseNet121(10, true, true);
      pass &&= checkVision(m, "DenseNet121", 3, 32, 32, 10, 12); }
    { var m = new SqueezeNet(10, true, 0.5, true);
      pass &&= checkVision(m, "SqueezeNet", 3, 32, 32, 10, 15); }
    { var m = new GoogLeNet(10, true, 0.4, true);
      pass &&= checkVision(m, "GoogLeNet", 3, 32, 32, 10, 12); }
    { var m = new NiN(10, true, 0.5, true);
      pass &&= checkVision(m, "NiN", 3, 32, 32, 10, 15); }
    { var m = new MLP(3*32*32, 256, 10, true);
      pass &&= checkVision(m, "MLP", 3, 32, 32, 10, 15); }
    { var m = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true);
      pass &&= checkVision(m, "ViT", 3, 32, 32, 10, 12); }
    { var m = new MLPMixer(32, 4, 3, 64, 2, 128, 256, 10, true);
      pass &&= checkVision(m, "MLPMixer", 3, 32, 32, 10, 12); }
    { var m = new BERT(32, 64, 4, 2, 128, 64, 0.0, true);
      pass &&= checkSeq(m, "BERT", 16, 32, 12); }

    writeln("\nmodels smoke test ", if pass then "PASSED" else "FAILED");
    if !pass then exit(1);
}
