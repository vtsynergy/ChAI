// Bridge-backed (libtorch) vision layers + AlexNet + ResNet50. Every layer
// holds parameters as owned BridgeTensors with requires_grad=true and routes
// all math through Bridge -> libtorch, the vision counterpart of the PyTorch
// models.
//
// Design follows the BridgeLayers idiom: explicit fields + explicit forward
// (no abstract base / heterogeneous container), and `list(owned X?)` for
// repeated blocks (mirrors BridgeTransformerEncoder). Residual adds use
// Bridge.addTwoArrays to preserve autograd identity.

module BridgeVision {
    public use Bridge;
    public use BridgeLayers;
    use CTypes;
    use List;
    use Math;

    // Conv-net operator fusion and channels_last switches, shared by every
    // vision model. Both are off by default.
    //   FuseOps      (declared in BridgeLayers, shared with the transformer
    //                layers) conv(+bias)->ReLU, BN->ReLU and BN->add->ReLU
    //                chains run as single fused training ops (fwd+bwd).
    //   ChannelsLast conv weights are stored NHWC, so cuDNN picks NHWC
    //                (tensor-core) kernels and activations stay NHWC.
    config const ChannelsLast = false;
    // Residual-block fusions (only with FuseOps): side gradients for the first
    // conv of each block, and the downsample BN folded into the block tail.
    // -sFuseResidual=false turns these two off and keeps the other fusions.
    config const FuseResidual = true;

    // Parameter factory helpers (module scope; field-init friendly).

    proc _nilBT(): owned BridgeTensor {
        var n: bridge_tensor_t;
        n.impl = nil;
        n.was_freed = false;
        return new BridgeTensor(n);
    }

    proc _convWeight(outCh: int, inCh: int, k: int): owned BridgeTensor {
        var sizes: [0..#4] uint(32) =
            [outCh: uint(32), inCh: uint(32), k: uint(32), k: uint(32)];
        const fanIn = inCh * k * k;
        var w = new BridgeTensor(
            bridgeKaimingUniform(c_ptrTo(sizes), 4: uint(32), fanIn: int(64), true));
        if ChannelsLast then bridgeParamToChannelsLast(w.handle);
        return w;
    }

    proc _nilHandle(): bridge_tensor_t {
        var n: bridge_tensor_t;
        n.impl = nil;
        n.was_freed = false;
        return n;
    }

    proc _convBias(outCh: int, inCh: int, k: int, hasBias: bool): owned BridgeTensor {
        if !hasBias then return _nilBT();
        var sizes: [0..#1] uint(32) = [outCh: uint(32)];
        const bound = 1.0 / sqrt((inCh * k * k): real(64));
        return new BridgeTensor(bridgeUniform(c_ptrTo(sizes), 1: uint(32), -bound, bound, true));
    }

    proc _vecOnes(c: int, rg: bool): owned BridgeTensor {
        var sizes: [0..#1] uint(32) = [c: uint(32)];
        return new BridgeTensor(bridgeOnes(c_ptrTo(sizes), 1: uint(32), rg));
    }

    proc _vecZeros(c: int, rg: bool): owned BridgeTensor {
        var sizes: [0..#1] uint(32) = [c: uint(32)];
        return new BridgeTensor(bridgeZeros(c_ptrTo(sizes), 1: uint(32), rg));
    }

    // Stateless op helpers (inline; no parameters).

    proc reluBT(const ref t: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(Bridge.relu(t.handle));

    proc maxPool2dBT(const ref t: borrowed BridgeTensor, k: int, s: int, p: int): owned BridgeTensor {
        if FuseOps then
            return new BridgeTensor(bridgeMaxPool2dFused(t.handle, k: int(32), s: int(32), p: int(32)));
        return new BridgeTensor(Bridge.maxPool2d(t.handle, k: int(32), s: int(32), p: int(32), 1: int(32)));
    }

    proc avgPool2dBT(const ref t: borrowed BridgeTensor, k: int, s: int, p: int): owned BridgeTensor do
        return new BridgeTensor(bridgeAvgPool2d(t.handle, k: int(32), s: int(32), p: int(32), false, true));

    proc adaptiveAvgPool2dBT(const ref t: borrowed BridgeTensor, oh: int, ow: int): owned BridgeTensor do
        return new BridgeTensor(bridgeAdaptiveAvgPool2d(t.handle, oh: int(32), ow: int(32)));

    proc addBT(const ref a: borrowed BridgeTensor, const ref b: borrowed BridgeTensor): owned BridgeTensor do
        return new BridgeTensor(Bridge.addTwoArrays(a.handle, b.handle));

    proc dropoutBT(const ref t: borrowed BridgeTensor, p: real(64), training: bool): owned BridgeTensor do
        return new BridgeTensor(Bridge.dropout(t.handle, p, training));

    // Flatten [B, C, H, W] -> [B, C*H*W].
    proc flatten2dBT(const ref t: borrowed BridgeTensor, B: int): owned BridgeTensor {
        const shp = t.getShape(4);
        const flatDim = shp(1) * shp(2) * shp(3);
        var sizes: [0..#2] int(64) = [B: int(64), flatDim: int(64)];
        return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
    }

    // BridgeConv2d (square kernels; NULL-bias tolerant).
    // weight: [outCh, inCh, k, k]; bias: [outCh] or nil.

    class BridgeConv2d {
        var inCh: int;
        var outCh: int;
        var k: int;
        var strideV: int;
        var padV: int;
        var hasBias: bool;
        var weight: owned BridgeTensor;
        var bias: owned BridgeTensor;

        proc init(inCh: int, outCh: int, k: int, stride: int = 1, padding: int = 0, hasBias: bool = false) {
            this.inCh = inCh;
            this.outCh = outCh;
            this.k = k;
            this.strideV = stride;
            this.padV = padding;
            this.hasBias = hasBias;
            this.weight = _convWeight(outCh, inCh, k);
            this.bias = _convBias(outCh, inCh, k, hasBias);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor do
            return new BridgeTensor(
                Bridge.conv2d(x.handle, weight.handle, bias.handle, strideV: int(32), padV: int(32)));

        // First conv of a residual block: x also feeds the skip path, so its
        // gradient has two parts. Fused: this conv's part is summed inside the
        // backward of the BN+ReLU that produced x (no separate add kernel).
        proc forwardSide(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps && FuseResidual && !hasBias then
                return new BridgeTensor(bridgeConv2dSide(x.handle, weight.handle,
                                                         strideV: int(32), padV: int(32)));
            return forward(x);
        }

        // conv -> (+bias) -> ReLU. Fused: bias-free conv, then one bias+ReLU op.
        proc forwardRelu(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps && hasBias {
                var c = new BridgeTensor(
                    Bridge.conv2d(x.handle, weight.handle, _nilHandle(), strideV: int(32), padV: int(32)));
                return new BridgeTensor(bridgeFusedBiasRelu(c.handle, bias.handle));
            }
            var c = forward(x);
            return reluBT(c.borrow());
        }

        // conv -> (+bias) -> ReLU -> max-pool. Fused: bias-free conv, then one
        // op computing relu(maxpool(z + bias)); the full-resolution ReLU output
        // is never materialized.
        proc forwardReluMaxPool(const ref x: borrowed BridgeTensor, pk: int, ps: int, pp: int): owned BridgeTensor {
            if FuseOps && hasBias {
                var c = new BridgeTensor(
                    Bridge.conv2d(x.handle, weight.handle, _nilHandle(), strideV: int(32), padV: int(32)));
                return new BridgeTensor(bridgeBiasReluMaxPool2d(c.handle, bias.handle,
                                                                pk: int(32), ps: int(32), pp: int(32)));
            }
            var r = forwardRelu(x);
            return maxPool2dBT(r.borrow(), pk, ps, pp);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            into.pushBack(weight.handle);
            if hasBias then into.pushBack(bias.handle);
        }
    }

    // BridgeBatchNorm2d. weight/bias are grad params; runningMean/runningVar
    // are non-grad buffers updated in place when training.

    class BridgeBatchNorm2d {
        var numFeatures: int;
        var momentum: real(64);
        var eps: real(64);
        var training: bool;
        var weight: owned BridgeTensor;
        var bias: owned BridgeTensor;
        var runningMean: owned BridgeTensor;
        var runningVar: owned BridgeTensor;

        proc init(numFeatures: int, momentum: real(64) = 0.1, eps: real(64) = 1e-5, training: bool = true) {
            this.numFeatures = numFeatures;
            this.momentum = momentum;
            this.eps = eps;
            this.training = training;
            this.weight = _vecOnes(numFeatures, true);
            this.bias = _vecZeros(numFeatures, true);
            this.runningMean = _vecZeros(numFeatures, false);
            this.runningVar = _vecOnes(numFeatures, false);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor do
            return new BridgeTensor(bridgeBatchNorm(
                x.handle, weight.handle, bias.handle,
                runningMean.handle, runningVar.handle,
                training, momentum, eps));

        // BN -> ReLU as one fused op.
        proc forwardRelu(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps then
                return new BridgeTensor(bridgeFusedBnRelu(
                    x.handle, _nilHandle(), weight.handle, bias.handle,
                    runningMean.handle, runningVar.handle, training, momentum, eps));
            var b = forward(x);
            return reluBT(b.borrow());
        }

        // BN -> (+residual) -> ReLU as one fused op (residual-block tail).
        proc forwardAddRelu(const ref x: borrowed BridgeTensor,
                            const ref residual: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps then
                return new BridgeTensor(bridgeFusedBnRelu(
                    x.handle, residual.handle, weight.handle, bias.handle,
                    runningMean.handle, runningVar.handle, training, momentum, eps));
            var b = forward(x);
            var s = addBT(b.borrow(), residual);
            return reluBT(s.borrow());
        }

        // relu(bn(x) + rbn(xr)): downsample-block tail, where the skip branch
        // is conv -> BN. Fused: both normalizations in one elementwise pass.
        proc forwardAddBnRelu(const ref x: borrowed BridgeTensor, rbn: borrowed BridgeBatchNorm2d,
                              const ref xr: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps && FuseResidual then
                return new BridgeTensor(bridgeFusedBn2AddRelu(
                    x.handle, weight.handle, bias.handle, runningMean.handle, runningVar.handle,
                    xr.handle, rbn.weight.handle, rbn.bias.handle, rbn.runningMean.handle,
                    rbn.runningVar.handle, training, momentum, eps));
            var r = rbn.forward(xr);
            return forwardAddRelu(x, r.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            into.pushBack(weight.handle);
            into.pushBack(bias.handle);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            into.pushBack(runningMean.handle);
            into.pushBack(runningVar.handle);
        }
        proc setTraining(t: bool) { this.training = t; }
    }

    // ResNet Bottleneck (expansion = 4). Standard post-activation torchvision
    // Bottleneck (conv-bn-relu x2, conv-bn, +id, relu).

    class Bottleneck {
        var conv1: owned BridgeConv2d;
        var bn1: owned BridgeBatchNorm2d;
        var conv2: owned BridgeConv2d;
        var bn2: owned BridgeBatchNorm2d;
        var conv3: owned BridgeConv2d;
        var bn3: owned BridgeBatchNorm2d;
        var hasDownsample: bool;
        var dsConv: owned BridgeConv2d?;
        var dsBn: owned BridgeBatchNorm2d?;

        proc init(inplanes: int, planes: int, stride: int = 1, hasDownsample: bool = false) {
            const outplanes = planes * 4;
            this.conv1 = new BridgeConv2d(inplanes, planes, 1, 1, 0, false);
            this.bn1 = new BridgeBatchNorm2d(planes);
            this.conv2 = new BridgeConv2d(planes, planes, 3, stride, 1, false);
            this.bn2 = new BridgeBatchNorm2d(planes);
            this.conv3 = new BridgeConv2d(planes, outplanes, 1, 1, 0, false);
            this.bn3 = new BridgeBatchNorm2d(outplanes);
            this.hasDownsample = hasDownsample;
            if hasDownsample {
                this.dsConv = new BridgeConv2d(inplanes, outplanes, 1, stride, 0, false);
                this.dsBn = new BridgeBatchNorm2d(outplanes);
            } else {
                this.dsConv = nil;
                this.dsBn = nil;
            }
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var o1 = conv1.forwardSide(x);
            var o1r = bn1.forwardRelu(o1.borrow());
            var o2 = conv2.forward(o1r.borrow());
            var o2r = bn2.forwardRelu(o2.borrow());
            var o3 = conv3.forward(o2r.borrow());
            if hasDownsample {
                var idc = dsConv!.forward(x);
                return bn3.forwardAddBnRelu(o3.borrow(), dsBn!, idc.borrow());
            }
            return bn3.forwardAddRelu(o3.borrow(), x);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); bn1.collectParams(into);
            conv2.collectParams(into); bn2.collectParams(into);
            conv3.collectParams(into); bn3.collectParams(into);
            if hasDownsample { dsConv!.collectParams(into); dsBn!.collectParams(into); }
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn1.collectBuffers(into); bn2.collectBuffers(into); bn3.collectBuffers(into);
            if hasDownsample then dsBn!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            bn1.setTraining(t); bn2.setTraining(t); bn3.setTraining(t);
            if hasDownsample then dsBn!.setTraining(t);
        }
    }

    // Build one ResNet stage of `numBlocks` bottlenecks into `stage`.
    // Returns the inplanes (= planes*4) for the next stage.
    proc _buildStage(ref stage: list(owned Bottleneck?), inplanes: int,
                     planes: int, numBlocks: int, stride: int): int {
        const outplanes = planes * 4;
        const needsDs = (stride != 1) || (inplanes != outplanes);
        stage.pushBack(new Bottleneck(inplanes, planes, stride, needsDs));
        for i in 1..<numBlocks do
            stage.pushBack(new Bottleneck(outplanes, planes, 1, false));
        return outplanes;
    }

    // ResNet50. cifar=true -> 3x3/s1 stem + no maxpool (32x32 inputs).
    //           cifar=false -> 7x7/s2 stem + 3x3/s2 maxpool (224x224 inputs).

    class ResNet50 {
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

        proc init(numClasses: int = 10, cifar: bool = true, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.training = training;
            if cifar then
                this.conv1 = new BridgeConv2d(3, 64, 3, 1, 1, false);
            else
                this.conv1 = new BridgeConv2d(3, 64, 7, 2, 3, false);
            this.bn1 = new BridgeBatchNorm2d(64);
            this.layer1 = new list(owned Bottleneck?);
            this.layer2 = new list(owned Bottleneck?);
            this.layer3 = new list(owned Bottleneck?);
            this.layer4 = new list(owned Bottleneck?);
            this.fc = new BridgeLinear(512 * 4, numClasses);
            init this;
            var inplanes = 64;
            inplanes = _buildStage(this.layer1, inplanes, 64, 3, 1);
            inplanes = _buildStage(this.layer2, inplanes, 128, 4, 2);
            inplanes = _buildStage(this.layer3, inplanes, 256, 6, 2);
            inplanes = _buildStage(this.layer4, inplanes, 512, 3, 2);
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

    // AlexNet (torchvision arch). adaptivePoolSize defaults to 6 (the 224x224
    // design point). For smaller inputs pass a smaller pool size so the
    // classifier input (256*poolSize^2) matches the feature-map size.
    // Convs have bias (matches torchvision).

    class AlexNet {
        var numClasses: int;
        var poolSize: int;
        var dropoutP: real(64);
        var training: bool;
        var conv1: owned BridgeConv2d;
        var conv2: owned BridgeConv2d;
        var conv3: owned BridgeConv2d;
        var conv4: owned BridgeConv2d;
        var conv5: owned BridgeConv2d;
        var fc1: owned BridgeLinear;
        var fc2: owned BridgeLinear;
        var fc3: owned BridgeLinear;

        proc init(numClasses: int = 10, adaptivePoolSize: int = 6,
                  dropoutP: real(64) = 0.5, training: bool = true) {
            this.numClasses = numClasses;
            this.poolSize = adaptivePoolSize;
            this.dropoutP = dropoutP;
            this.training = training;
            this.conv1 = new BridgeConv2d(3, 64, 11, 4, 2, true);
            this.conv2 = new BridgeConv2d(64, 192, 5, 1, 2, true);
            this.conv3 = new BridgeConv2d(192, 384, 3, 1, 1, true);
            this.conv4 = new BridgeConv2d(384, 256, 3, 1, 1, true);
            this.conv5 = new BridgeConv2d(256, 256, 3, 1, 1, true);
            this.fc1 = new BridgeLinear(256 * adaptivePoolSize * adaptivePoolSize, 4096);
            this.fc2 = new BridgeLinear(4096, 4096);
            this.fc3 = new BridgeLinear(4096, numClasses);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var p1 = conv1.forwardReluMaxPool(x, 3, 2, 0);
            var p2 = conv2.forwardReluMaxPool(p1.borrow(), 3, 2, 0);
            var r3 = conv3.forwardRelu(p2.borrow());
            var r4 = conv4.forwardRelu(r3.borrow());
            var p5 = conv5.forwardReluMaxPool(r4.borrow(), 3, 2, 0);
            var ap = adaptiveAvgPool2dBT(p5.borrow(), poolSize, poolSize);
            var flat = flatten2dBT(ap.borrow(), B);
            var d1 = dropoutBT(flat.borrow(), dropoutP, training);
            var f1r = fc1.forwardRelu(d1.borrow());
            var d2 = dropoutBT(f1r.borrow(), dropoutP, training);
            var f2r = fc2.forwardRelu(d2.borrow());
            return fc3.forward(f2r.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into); conv2.collectParams(into); conv3.collectParams(into);
            conv4.collectParams(into); conv5.collectParams(into);
            fc1.collectParams(into); fc2.collectParams(into); fc3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // none
        proc setTraining(t: bool) { this.training = t; }
    }
}
