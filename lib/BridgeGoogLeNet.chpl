// GoogLeNet / Inception-v1 (main path only; no auxiliary classifiers) on the
// Bridge (libtorch) path. BN-Inception style: BatchNorm after every conv for
// stable training. Mirrors lib/BridgeVision idiom (explicit fields + explicit
// forward, list(owned X?) for repeated blocks, helper ops from BridgeVision).
// The PyTorch counterpart (benchmarks/pytorch/models.py) mirrors this
// layer-for-layer so named_parameters() ordering / counts match.

module BridgeGoogLeNet {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    use CTypes;
    use List;
    use Math;

    // ConvBNReLU: conv(bias=false) -> BatchNorm2d -> ReLU.

    class ConvBNReLU {
        var conv: owned BridgeConv2d;
        var bn: owned BridgeBatchNorm2d;

        proc init(inCh: int, outCh: int, k: int, stride: int = 1, padding: int = 0) {
            this.conv = new BridgeConv2d(inCh, outCh, k, stride, padding, false);
            this.bn = new BridgeBatchNorm2d(outCh);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var c = conv.forward(x);
            return bn.forwardRelu(c.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv.collectParams(into); bn.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn.collectBuffers(into);
        }
        proc setTraining(t: bool) { bn.setTraining(t); }
    }

    // Inception block: four parallel branches, concatenated along channels.
    //   b1 = ConvBNReLU(in, n1, 1)
    //   b2 = ConvBNReLU(in, n3red, 1) -> ConvBNReLU(n3red, n3, 3, p1)
    //   b3 = ConvBNReLU(in, n5red, 1) -> ConvBNReLU(n5red, n5, 5, p2)
    //   b4 = maxPool(3,1,1) -> ConvBNReLU(in, poolproj, 1)
    // output channels = n1 + n3 + n5 + poolproj

    class Inception {
        var b1: owned ConvBNReLU;
        var b2a: owned ConvBNReLU;
        var b2b: owned ConvBNReLU;
        var b3a: owned ConvBNReLU;
        var b3b: owned ConvBNReLU;
        var b4: owned ConvBNReLU;

        proc init(inCh: int, n1: int, n3red: int, n3: int,
                  n5red: int, n5: int, poolproj: int) {
            this.b1 = new ConvBNReLU(inCh, n1, 1, 1, 0);
            this.b2a = new ConvBNReLU(inCh, n3red, 1, 1, 0);
            this.b2b = new ConvBNReLU(n3red, n3, 3, 1, 1);
            this.b3a = new ConvBNReLU(inCh, n5red, 1, 1, 0);
            this.b3b = new ConvBNReLU(n5red, n5, 5, 1, 2);
            this.b4 = new ConvBNReLU(inCh, poolproj, 1, 1, 0);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            // Whole block as one fused op (merged 1x1 head conv,
            // in-place concatenation, pool gradient accumulated in place).
            // NHWC only; the bridge falls back to the unfused ops otherwise.
            if FuseOps && ChannelsLast {
                var w:  [0..#6] bridge_tensor_t = [b1.conv.weight.handle, b2a.conv.weight.handle,
                    b2b.conv.weight.handle, b3a.conv.weight.handle, b3b.conv.weight.handle, b4.conv.weight.handle];
                var g:  [0..#6] bridge_tensor_t = [b1.bn.weight.handle, b2a.bn.weight.handle,
                    b2b.bn.weight.handle, b3a.bn.weight.handle, b3b.bn.weight.handle, b4.bn.weight.handle];
                var bb: [0..#6] bridge_tensor_t = [b1.bn.bias.handle, b2a.bn.bias.handle,
                    b2b.bn.bias.handle, b3a.bn.bias.handle, b3b.bn.bias.handle, b4.bn.bias.handle];
                var rm: [0..#6] bridge_tensor_t = [b1.bn.runningMean.handle, b2a.bn.runningMean.handle,
                    b2b.bn.runningMean.handle, b3a.bn.runningMean.handle, b3b.bn.runningMean.handle,
                    b4.bn.runningMean.handle];
                var rv: [0..#6] bridge_tensor_t = [b1.bn.runningVar.handle, b2a.bn.runningVar.handle,
                    b2b.bn.runningVar.handle, b3a.bn.runningVar.handle, b3b.bn.runningVar.handle,
                    b4.bn.runningVar.handle];
                return new BridgeTensor(bridgeInceptionFused(x.handle, c_ptrTo(w), c_ptrTo(g),
                    c_ptrTo(bb), c_ptrTo(rm), c_ptrTo(rv), b1.bn.training, b1.bn.momentum, b1.bn.eps));
            }
            var o1 = b1.forward(x);
            var o2r = b2a.forward(x);
            var o2 = b2b.forward(o2r.borrow());
            var o3r = b3a.forward(x);
            var o3 = b3b.forward(o3r.borrow());
            var o4p = maxPool2dBT(x, 3, 1, 1);
            var o4 = b4.forward(o4p.borrow());
            var handles = new list(bridge_tensor_t);
            handles.pushBack(o1.handle);
            handles.pushBack(o2.handle);
            handles.pushBack(o3.handle);
            handles.pushBack(o4.handle);
            return catBTHandles(handles, 1);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            b1.collectParams(into);
            b2a.collectParams(into); b2b.collectParams(into);
            b3a.collectParams(into); b3b.collectParams(into);
            b4.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            b1.collectBuffers(into);
            b2a.collectBuffers(into); b2b.collectBuffers(into);
            b3a.collectBuffers(into); b3b.collectBuffers(into);
            b4.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            b1.setTraining(t);
            b2a.setTraining(t); b2b.setTraining(t);
            b3a.setTraining(t); b3b.setTraining(t);
            b4.setTraining(t);
        }
    }

    // GoogLeNet. cifar=true keeps 32x32 spatial (3x3/s1 stem only, no early
    // maxpool); cifar=false uses the ImageNet stem (7x7/s2, maxpool, 1x1, 3x3,
    // maxpool). Inception channel configs are the standard Inception-v1 ones.
    // Reductions: maxpool(3,2,1) between inc3b/inc4a and inc4e/inc5a.
    // Head: globalavgpool(1,1) -> dropout(0.4) -> flatten -> Linear(1024,classes)

    class GoogLeNet {
        var numClasses: int;
        var cifar: bool;
        var dropoutP: real(64);
        var training: bool;
        var hasImagenetStem: bool;
        // Stem
        var stem1: owned ConvBNReLU;           // cifar: 3x3/s1; imagenet: 7x7/s2
        var stem2: owned ConvBNReLU?;          // imagenet 1x1 reduce
        var stem3: owned ConvBNReLU?;          // imagenet 3x3
        // Inception blocks
        var inc3a: owned Inception;
        var inc3b: owned Inception;
        var inc4a: owned Inception;
        var inc4b: owned Inception;
        var inc4c: owned Inception;
        var inc4d: owned Inception;
        var inc4e: owned Inception;
        var inc5a: owned Inception;
        var inc5b: owned Inception;
        // Head
        var fc: owned BridgeLinear;

        proc init(numClasses: int = 10, cifar: bool = true,
                  dropoutP: real(64) = 0.4, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.dropoutP = dropoutP;
            this.training = training;
            this.hasImagenetStem = !cifar;
            if cifar {
                this.stem1 = new ConvBNReLU(3, 64, 3, 1, 1);
                this.stem2 = nil;
                this.stem3 = nil;
            } else {
                this.stem1 = new ConvBNReLU(3, 64, 7, 2, 3);
                this.stem2 = new ConvBNReLU(64, 64, 1, 1, 0);
                this.stem3 = new ConvBNReLU(64, 192, 3, 1, 1);
            }
            // Stem output channels feed inc3a: cifar stem -> 64, imagenet stem -> 192.
            const stemOut = if cifar then 64 else 192;
            this.inc3a = new Inception(stemOut,  64,  96, 128, 16,  32,  32);
            this.inc3b = new Inception(256, 128, 128, 192, 32,  96,  64);
            this.inc4a = new Inception(480, 192,  96, 208, 16,  48,  64);
            this.inc4b = new Inception(512, 160, 112, 224, 24,  64,  64);
            this.inc4c = new Inception(512, 128, 128, 256, 24,  64,  64);
            this.inc4d = new Inception(512, 112, 144, 288, 32,  64,  64);
            this.inc4e = new Inception(528, 256, 160, 320, 32, 128, 128);
            this.inc5a = new Inception(832, 256, 160, 320, 32, 128, 128);
            this.inc5b = new Inception(832, 384, 192, 384, 48, 128, 128);
            this.fc = new BridgeLinear(1024, numClasses);
            init this;
        }

        proc stem(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var s1 = stem1.forward(x);
            if !hasImagenetStem then return s1;
            // ImageNet stem: maxpool, 1x1, 3x3, maxpool.
            var p1 = maxPool2dBT(s1.borrow(), 3, 2, 1);
            var s2 = stem2!.forward(p1.borrow());
            var s3 = stem3!.forward(s2.borrow());
            return maxPool2dBT(s3.borrow(), 3, 2, 1);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = stem(x);
            cur = inc3a.forward(cur.borrow());
            cur = inc3b.forward(cur.borrow());
            cur = maxPool2dBT(cur.borrow(), 3, 2, 1);
            cur = inc4a.forward(cur.borrow());
            cur = inc4b.forward(cur.borrow());
            cur = inc4c.forward(cur.borrow());
            cur = inc4d.forward(cur.borrow());
            cur = inc4e.forward(cur.borrow());
            cur = maxPool2dBT(cur.borrow(), 3, 2, 1);
            cur = inc5a.forward(cur.borrow());
            cur = inc5b.forward(cur.borrow());
            var pooled = adaptiveAvgPool2dBT(cur.borrow(), 1, 1);
            var dropped = dropoutBT(pooled.borrow(), dropoutP, training);
            var flat = flatten2dBT(dropped.borrow(), B);
            return fc.forward(flat.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            stem1.collectParams(into);
            if hasImagenetStem { stem2!.collectParams(into); stem3!.collectParams(into); }
            inc3a.collectParams(into); inc3b.collectParams(into);
            inc4a.collectParams(into); inc4b.collectParams(into);
            inc4c.collectParams(into); inc4d.collectParams(into);
            inc4e.collectParams(into);
            inc5a.collectParams(into); inc5b.collectParams(into);
            fc.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            stem1.collectBuffers(into);
            if hasImagenetStem { stem2!.collectBuffers(into); stem3!.collectBuffers(into); }
            inc3a.collectBuffers(into); inc3b.collectBuffers(into);
            inc4a.collectBuffers(into); inc4b.collectBuffers(into);
            inc4c.collectBuffers(into); inc4d.collectBuffers(into);
            inc4e.collectBuffers(into);
            inc5a.collectBuffers(into); inc5b.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            stem1.setTraining(t);
            if hasImagenetStem { stem2!.setTraining(t); stem3!.setTraining(t); }
            inc3a.setTraining(t); inc3b.setTraining(t);
            inc4a.setTraining(t); inc4b.setTraining(t);
            inc4c.setTraining(t); inc4d.setTraining(t);
            inc4e.setTraining(t);
            inc5a.setTraining(t); inc5b.setTraining(t);
        }
    }
}
