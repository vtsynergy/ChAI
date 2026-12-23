// Common architectures on the libtorch bridge, reusing the
// BridgeVision idiom (explicit fields + explicit forward, list(owned X?) for
// repeated blocks, helper ops from BridgeVision). Includes:
//   - VGG 11/13/16/19  (+optional BatchNorm)
//   - ResNet 18/34     (BasicBlock)  and ResNet 101/152 (Bottleneck)
//   - LeNet-5
// PyTorch counterparts mirror these exactly (benchmarks/pytorch/models.py).

module BridgeZoo {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;   // BridgeConv2d, BridgeBatchNorm2d, Bottleneck,
                               // _buildStage, reluBT/maxPool2dBT/adaptiveAvgPool2dBT/
                               // flatten2dBT/dropoutBT/addBT helpers.
    use CTypes;
    use List;
    use Math;

    // Concat helpers (channel dim=1 by default) for DenseNet / Inception / etc.
    proc catBT2(const ref a: borrowed BridgeTensor, const ref b: borrowed BridgeTensor,
                dim: int = 1): owned BridgeTensor {
        var arr: [0..#2] bridge_tensor_t = [a.handle, b.handle];
        return new BridgeTensor(bridgeCat(c_ptrTo(arr), 2: uint(32), dim: int(64)));
    }
    // Concat a runtime list of tensor handles along `dim`.
    proc catBTHandles(ref handles: list(bridge_tensor_t), dim: int = 1): owned BridgeTensor {
        var arr: [0..#handles.size] bridge_tensor_t;
        for i in 0..#handles.size do arr[i] = handles[i];
        return new BridgeTensor(bridgeCat(c_ptrTo(arr), handles.size: uint(32), dim: int(64)));
    }

    // VGG (configurable). cfg entries: positive = conv out-channels (3x3,p1),
    // -1 = maxpool(2,2). Classifier mirrors torchvision: adaptiveAvgPool(p) ->
    // flatten -> fc(512*p*p,4096) -> relu -> drop -> fc(4096,4096) -> relu ->
    // drop -> fc(4096,classes). Conv bias only when no BatchNorm.

    proc fillVggCfg(ref cfg: list(int), variant: string) {
        select variant {
            when "vgg11" do for v in [64,-1,128,-1,256,256,-1,512,512,-1,512,512,-1] do cfg.pushBack(v);
            when "vgg13" do for v in [64,64,-1,128,128,-1,256,256,-1,512,512,-1,512,512,-1] do cfg.pushBack(v);
            when "vgg16" do for v in [64,64,-1,128,128,-1,256,256,256,-1,512,512,512,-1,512,512,512,-1] do cfg.pushBack(v);
            when "vgg19" do for v in [64,64,-1,128,128,-1,256,256,256,256,-1,512,512,512,512,-1,512,512,512,512,-1] do cfg.pushBack(v);
            otherwise do halt("unknown vgg variant: " + variant);
        }
    }

    class VGG {
        var numClasses: int;
        var poolSize: int;
        var dropoutP: real(64);
        var useBN: bool;
        var training: bool;
        var cfg: list(int);
        var convs: list(owned BridgeConv2d?);
        var bns: list(owned BridgeBatchNorm2d?);
        var fc1: owned BridgeLinear;
        var fc2: owned BridgeLinear;
        var fc3: owned BridgeLinear;

        proc init(variant: string = "vgg16", numClasses: int = 10,
                  adaptivePoolSize: int = 7, dropoutP: real(64) = 0.5,
                  useBN: bool = true, training: bool = true) {
            this.numClasses = numClasses;
            this.poolSize = adaptivePoolSize;
            this.dropoutP = dropoutP;
            this.useBN = useBN;
            this.training = training;
            this.cfg = new list(int);
            this.convs = new list(owned BridgeConv2d?);
            this.bns = new list(owned BridgeBatchNorm2d?);
            this.fc1 = new BridgeLinear(512 * adaptivePoolSize * adaptivePoolSize, 4096);
            this.fc2 = new BridgeLinear(4096, 4096);
            this.fc3 = new BridgeLinear(4096, numClasses);
            init this;
            fillVggCfg(this.cfg, variant);
            var inCh = 3;
            for vi in 0..<this.cfg.size {
                const v = this.cfg[vi];
                if v != -1 {
                    this.convs.pushBack(new BridgeConv2d(inCh, v, 3, 1, 1, !useBN));
                    if useBN then this.bns.pushBack(new BridgeBatchNorm2d(v));
                    else this.bns.pushBack(nil);
                    inCh = v;
                }
            }
        }

        proc applyConv(ci: int, const ref inp: borrowed BridgeTensor): owned BridgeTensor {
            if useBN {
                var c = convs[ci]!.forward(inp);
                return bns[ci]!.forwardRelu(c.borrow());
            }
            return convs[ci]!.forwardRelu(inp);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = applyConv(0, x);
            var ci = 1;
            for vi in 1..<cfg.size {
                if cfg[vi] == -1 then cur = maxPool2dBT(cur.borrow(), 2, 2, 0);
                else { cur = applyConv(ci, cur.borrow()); ci += 1; }
            }
            var ap = adaptiveAvgPool2dBT(cur.borrow(), poolSize, poolSize);
            var flat = flatten2dBT(ap.borrow(), B);
            var d1 = dropoutBT(flat.borrow(), dropoutP, training);
            var r1 = fc1.forwardRelu(d1.borrow());
            var d2 = dropoutBT(r1.borrow(), dropoutP, training);
            var r2 = fc2.forwardRelu(d2.borrow());
            return fc3.forward(r2.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            for ci in 0..<convs.size {
                convs[ci]!.collectParams(into);
                if useBN then bns[ci]!.collectParams(into);
            }
            fc1.collectParams(into); fc2.collectParams(into); fc3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            if useBN then for ci in 0..<bns.size do bns[ci]!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            if useBN then for ci in 0..<bns.size do bns[ci]!.setTraining(t);
        }
    }

    // ResNet BasicBlock (expansion = 1) -> ResNet18/34.

    class BasicBlock {
        var conv1: owned BridgeConv2d;
        var bn1: owned BridgeBatchNorm2d;
        var conv2: owned BridgeConv2d;
        var bn2: owned BridgeBatchNorm2d;
        var hasDownsample: bool;
        var dsConv: owned BridgeConv2d?;
        var dsBn: owned BridgeBatchNorm2d?;

        proc init(inplanes: int, planes: int, stride: int = 1, hasDownsample: bool = false) {
            this.conv1 = new BridgeConv2d(inplanes, planes, 3, stride, 1, false);
            this.bn1 = new BridgeBatchNorm2d(planes);
            this.conv2 = new BridgeConv2d(planes, planes, 3, 1, 1, false);
            this.bn2 = new BridgeBatchNorm2d(planes);
            this.hasDownsample = hasDownsample;
            if hasDownsample {
                this.dsConv = new BridgeConv2d(inplanes, planes, 1, stride, 0, false);
                this.dsBn = new BridgeBatchNorm2d(planes);
            } else {
                this.dsConv = nil;
                this.dsBn = nil;
            }
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var o1 = conv1.forwardSide(x);
            var o1r = bn1.forwardRelu(o1.borrow());
            var o2 = conv2.forward(o1r.borrow());
            if hasDownsample {
                var idc = dsConv!.forward(x);
                return bn2.forwardAddBnRelu(o2.borrow(), dsBn!, idc.borrow());
            }
            return bn2.forwardAddRelu(o2.borrow(), x);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); bn1.collectParams(into);
            conv2.collectParams(into); bn2.collectParams(into);
            if hasDownsample { dsConv!.collectParams(into); dsBn!.collectParams(into); }
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn1.collectBuffers(into); bn2.collectBuffers(into);
            if hasDownsample then dsBn!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            bn1.setTraining(t); bn2.setTraining(t);
            if hasDownsample then dsBn!.setTraining(t);
        }
    }

    proc _buildStageBasic(ref stage: list(owned BasicBlock?), inplanes: int,
                          planes: int, numBlocks: int, stride: int): int {
        const needsDs = (stride != 1) || (inplanes != planes);
        stage.pushBack(new BasicBlock(inplanes, planes, stride, needsDs));
        for i in 1..<numBlocks do stage.pushBack(new BasicBlock(planes, planes, 1, false));
        return planes;
    }

    // ResNet with BasicBlock (18/34). counts = (n1,n2,n3,n4).
    class ResNetBasic {
        var numClasses: int;
        var cifar: bool;
        var training: bool;
        var conv1: owned BridgeConv2d;
        var bn1: owned BridgeBatchNorm2d;
        var layer1: list(owned BasicBlock?);
        var layer2: list(owned BasicBlock?);
        var layer3: list(owned BasicBlock?);
        var layer4: list(owned BasicBlock?);
        var fc: owned BridgeLinear;

        proc init(n1: int, n2: int, n3: int, n4: int,
                  numClasses: int = 10, cifar: bool = true, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.training = training;
            if cifar then this.conv1 = new BridgeConv2d(3, 64, 3, 1, 1, false);
            else this.conv1 = new BridgeConv2d(3, 64, 7, 2, 3, false);
            this.bn1 = new BridgeBatchNorm2d(64);
            this.layer1 = new list(owned BasicBlock?);
            this.layer2 = new list(owned BasicBlock?);
            this.layer3 = new list(owned BasicBlock?);
            this.layer4 = new list(owned BasicBlock?);
            this.fc = new BridgeLinear(512, numClasses);
            init this;
            var inplanes = 64;
            inplanes = _buildStageBasic(this.layer1, inplanes, 64, n1, 1);
            inplanes = _buildStageBasic(this.layer2, inplanes, 128, n2, 2);
            inplanes = _buildStageBasic(this.layer3, inplanes, 256, n3, 2);
            inplanes = _buildStageBasic(this.layer4, inplanes, 512, n4, 2);
        }

        proc stem(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var c1 = conv1.forward(x);
            var r1 = bn1.forwardRelu(c1.borrow());
            if cifar then return r1;
            return maxPool2dBT(r1.borrow(), 3, 2, 1);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = stem(x);
            for i in 0..<layer1.size do cur = layer1[i]!.forward(cur.borrow());
            for i in 0..<layer2.size do cur = layer2[i]!.forward(cur.borrow());
            for i in 0..<layer3.size do cur = layer3[i]!.forward(cur.borrow());
            for i in 0..<layer4.size do cur = layer4[i]!.forward(cur.borrow());
            var pooled = adaptiveAvgPool2dBT(cur.borrow(), 1, 1);
            var flat = flatten2dBT(pooled.borrow(), B);
            return fc.forward(flat.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); bn1.collectParams(into);
            for i in 0..<layer1.size do layer1[i]!.collectParams(into);
            for i in 0..<layer2.size do layer2[i]!.collectParams(into);
            for i in 0..<layer3.size do layer3[i]!.collectParams(into);
            for i in 0..<layer4.size do layer4[i]!.collectParams(into);
            fc.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn1.collectBuffers(into);
            for i in 0..<layer1.size do layer1[i]!.collectBuffers(into);
            for i in 0..<layer2.size do layer2[i]!.collectBuffers(into);
            for i in 0..<layer3.size do layer3[i]!.collectBuffers(into);
            for i in 0..<layer4.size do layer4[i]!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            bn1.setTraining(t);
            for i in 0..<layer1.size do layer1[i]!.setTraining(t);
            for i in 0..<layer2.size do layer2[i]!.setTraining(t);
            for i in 0..<layer3.size do layer3[i]!.setTraining(t);
            for i in 0..<layer4.size do layer4[i]!.setTraining(t);
        }
    }

    // ResNet with Bottleneck (101/152), reuses BridgeVision.Bottleneck/_buildStage.
    class ResNetBottleneck {
        var numClasses: int;
        var cifar: bool;
        var training: bool;
        var conv1: owned BridgeConv2d;
        var bn1: owned BridgeBatchNorm2d;
        var layer1: list(owned Bottleneck?);
        var layer2: list(owned Bottleneck?);
        var layer3: list(owned Bottleneck?);
        var layer4: list(owned Bottleneck?);
        var fc: owned BridgeLinear;

        proc init(n1: int, n2: int, n3: int, n4: int,
                  numClasses: int = 10, cifar: bool = true, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.training = training;
            if cifar then this.conv1 = new BridgeConv2d(3, 64, 3, 1, 1, false);
            else this.conv1 = new BridgeConv2d(3, 64, 7, 2, 3, false);
            this.bn1 = new BridgeBatchNorm2d(64);
            this.layer1 = new list(owned Bottleneck?);
            this.layer2 = new list(owned Bottleneck?);
            this.layer3 = new list(owned Bottleneck?);
            this.layer4 = new list(owned Bottleneck?);
            this.fc = new BridgeLinear(512 * 4, numClasses);
            init this;
            var inplanes = 64;
            inplanes = _buildStage(this.layer1, inplanes, 64, n1, 1);
            inplanes = _buildStage(this.layer2, inplanes, 128, n2, 2);
            inplanes = _buildStage(this.layer3, inplanes, 256, n3, 2);
            inplanes = _buildStage(this.layer4, inplanes, 512, n4, 2);
        }

        proc stem(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var c1 = conv1.forward(x);
            var r1 = bn1.forwardRelu(c1.borrow());
            if cifar then return r1;
            return maxPool2dBT(r1.borrow(), 3, 2, 1);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = stem(x);
            for i in 0..<layer1.size do cur = layer1[i]!.forward(cur.borrow());
            for i in 0..<layer2.size do cur = layer2[i]!.forward(cur.borrow());
            for i in 0..<layer3.size do cur = layer3[i]!.forward(cur.borrow());
            for i in 0..<layer4.size do cur = layer4[i]!.forward(cur.borrow());
            var pooled = adaptiveAvgPool2dBT(cur.borrow(), 1, 1);
            var flat = flatten2dBT(pooled.borrow(), B);
            return fc.forward(flat.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); bn1.collectParams(into);
            for i in 0..<layer1.size do layer1[i]!.collectParams(into);
            for i in 0..<layer2.size do layer2[i]!.collectParams(into);
            for i in 0..<layer3.size do layer3[i]!.collectParams(into);
            for i in 0..<layer4.size do layer4[i]!.collectParams(into);
            fc.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn1.collectBuffers(into);
            for i in 0..<layer1.size do layer1[i]!.collectBuffers(into);
            for i in 0..<layer2.size do layer2[i]!.collectBuffers(into);
            for i in 0..<layer3.size do layer3[i]!.collectBuffers(into);
            for i in 0..<layer4.size do layer4[i]!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            bn1.setTraining(t);
            for i in 0..<layer1.size do layer1[i]!.setTraining(t);
            for i in 0..<layer2.size do layer2[i]!.setTraining(t);
            for i in 0..<layer3.size do layer3[i]!.setTraining(t);
            for i in 0..<layer4.size do layer4[i]!.setTraining(t);
        }
    }

    // LeNet-5 (classic). 3x32x32 -> conv(6,5) -> pool -> conv(16,5) -> pool ->
    // fc(400,120) -> fc(120,84) -> fc(84,classes). Convs have bias.

    class LeNet5 {
        var numClasses: int;
        var training: bool;
        var conv1: owned BridgeConv2d;
        var conv2: owned BridgeConv2d;
        var fc1: owned BridgeLinear;
        var fc2: owned BridgeLinear;
        var fc3: owned BridgeLinear;

        proc init(numClasses: int = 10, inCh: int = 3, training: bool = true) {
            this.numClasses = numClasses;
            this.training = training;
            this.conv1 = new BridgeConv2d(inCh, 6, 5, 1, 0, true);
            this.conv2 = new BridgeConv2d(6, 16, 5, 1, 0, true);
            this.fc1 = new BridgeLinear(16 * 5 * 5, 120);
            this.fc2 = new BridgeLinear(120, 84);
            this.fc3 = new BridgeLinear(84, numClasses);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var c1 = conv1.forward(x);
            var r1 = reluBT(c1.borrow());
            var p1 = maxPool2dBT(r1.borrow(), 2, 2, 0);
            var c2 = conv2.forward(p1.borrow());
            var r2 = reluBT(c2.borrow());
            var p2 = maxPool2dBT(r2.borrow(), 2, 2, 0);
            var flat = flatten2dBT(p2.borrow(), B);
            var f1 = fc1.forward(flat.borrow());
            var f1r = reluBT(f1.borrow());
            var f2 = fc2.forward(f1r.borrow());
            var f2r = reluBT(f2.borrow());
            return fc3.forward(f2r.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); conv2.collectParams(into);
            fc1.collectParams(into); fc2.collectParams(into); fc3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }
        proc setTraining(t: bool) { this.training = t; }
    }
}
