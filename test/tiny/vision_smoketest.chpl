// vision smoke test: build ResNet50 (CIFAR stem) and AlexNet on the libtorch
// bridge, forward small inputs, verify output shapes and parameter counts, and
// train a few steps with cross-entropy to confirm the autograd graph flows
// through conv/batchnorm/pool/residual and the loss drops.
//
// Defaults to GPU (exercises cuDNN conv/bn). Override with -sDevice=cpu.

use Bridge;
use BridgeLayers;
use BridgeVision;
use CTypes;
use List;

config const Device: string = "gpu";
config const B = 4;
config const Steps = 20;
config const NumClasses = 10;

proc makeRandnInput(B: int, C: int, H: int, W: int): owned BridgeTensor {
    var sizes: [0..#4] uint(32) = [B: uint(32), C: uint(32), H: uint(32), W: uint(32)];
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 4: uint(32), false));
}

proc makeLabels(B: int, numClasses: int): owned BridgeTensor {
    var labels: [0..#B] int(64);
    for i in 0..#B do labels[i] = (i % numClasses): int(64);
    var lsizes: [0..#1] uint(32) = [B: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(labels): c_ptr(int(64)), c_ptrTo(lsizes), 1: uint(32)));
}

proc countParams(const ref m): int {
    var lst = new list(bridge_tensor_t);
    m.collectParams(lst);
    return lst.size;
}
proc countBuffers(const ref m): int {
    var lst = new list(bridge_tensor_t);
    m.collectBuffers(lst);
    return lst.size;
}

proc trainOne(const ref model, const ref x: borrowed BridgeTensor,
              const ref target: borrowed BridgeTensor, B: int,
              steps: int, lr: real(64)): (real(32), real(32)) {
    var params = collectParamsArray(model);
    var opt = new Adam(params, lr=lr);
    var first: real(32) = 0.0;
    var last: real(32) = 0.0;
    for s in 1..steps {
        opt.zeroGrad();
        var logits = model.forward(x, B);
        var loss = crossEntropyLoss(logits.borrow(), target);
        loss.backward();
        opt.step();
        const lv = loss.item();
        if s == 1 then first = lv;
        if s == steps then last = lv;
        if s == 1 || s % 5 == 0 || s == steps then
            writeln("  step ", s, "  loss = ", lv);
    }
    return (first, last);
}

proc main() {
    writeln("vision smoke test");
    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] device = CUDA:", Bridge.defaultDeviceId() - 1);
    } else {
        writeln("[ChAI] device = CPU");
    }
    var pass = true;

    // ResNet50 (CIFAR stem)
    writeln("\nResNet50 (CIFAR, 32x32)");
    {
        var model = new ResNet50(numClasses=NumClasses, cifar=true, training=true);
        const np = countParams(model);
        const nb = countBuffers(model);
        writeln("ResNet50 param tensors = ", np, "  buffer tensors = ", nb);
        const pOk = (np == 161 && nb == 106);
        if !pOk then writeln("  WARN: expected 161 params / 106 buffers (torchvision ResNet50)");

        var x = makeRandnInput(B, 3, 32, 32);
        var target = makeLabels(B, NumClasses);

        var probe = model.forward(x.borrow(), B);
        const shp = probe.getShape(2);
        writeln("ResNet50 output shape = ", shp);
        const sOk = (shp(0) == B && shp(1) == NumClasses);

        const (f, l) = trainOne(model, x.borrow(), target.borrow(), B, Steps, 1e-3);
        writeln("ResNet50 loss ", f, " -> ", l);
        const lOk = (l < f);
        pass &&= (pOk && sOk && lOk);
        writeln("ResNet50: ", if (pOk && sOk && lOk) then "OK" else "FAIL");
    }

    // AlexNet (poolSize=1, 64x64)
    writeln("\nAlexNet (poolSize=1, 64x64)");
    {
        var model = new AlexNet(numClasses=NumClasses, adaptivePoolSize=1,
                                dropoutP=0.0, training=true);
        const np = countParams(model);
        writeln("AlexNet param tensors = ", np);
        const pOk = (np == 16); // 5 convs*2 + 3 fc*2

        var x = makeRandnInput(B, 3, 64, 64);
        var target = makeLabels(B, NumClasses);

        var probe = model.forward(x.borrow(), B);
        const shp = probe.getShape(2);
        writeln("AlexNet output shape = ", shp);
        const sOk = (shp(0) == B && shp(1) == NumClasses);

        const (f, l) = trainOne(model, x.borrow(), target.borrow(), B, Steps, 1e-3);
        writeln("AlexNet loss ", f, " -> ", l);
        const lOk = (l < f);
        pass &&= (pOk && sOk && lOk);
        writeln("AlexNet: ", if (pOk && sOk && lOk) then "OK" else "FAIL");
    }

    writeln("\nvision smoke test ", if pass then "PASSED" else "FAILED", "");
    if !pass then exit(1);
}
