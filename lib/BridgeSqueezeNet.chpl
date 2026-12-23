// SqueezeNet 1.1 on the libtorch bridge, reusing the BridgeVision idiom
// (explicit fields + explicit forward, list(owned X?) for repeated blocks,
// helper ops from BridgeVision/BridgeZoo).
//
// SqueezeNet 1.1 (Iandola et al.). Fire modules: a 1x1 "squeeze" conv (+ReLU)
// followed by two parallel "expand" branches (1x1 and 3x3 pad1, each +ReLU)
// whose outputs are concatenated along the channel dim. No BatchNorm, no final
// Linear: the classifier is a 1x1 conv to numClasses then global avg pool.
//
// PyTorch counterpart mirrors this exactly (benchmarks/pytorch/models.py): same
// bias choices (all convs have bias), same block order, same channel widths.

module BridgeSqueezeNet {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    use CTypes;
    use List;
    use Math;

    // Fire module: squeeze(1x1)+ReLU -> [expand1x1+ReLU || expand3x3 pad1+ReLU]
    // concatenated along channels. Output channels = e1x1 + e3x3.
    // All convs have bias (matches torchvision SqueezeNet).

    class Fire {
        var inCh: int;
        var squeezeCh: int;
        var e1Ch: int;
        var e3Ch: int;
        var squeeze: owned BridgeConv2d;
        var expand1: owned BridgeConv2d;
        var expand3: owned BridgeConv2d;

        proc init(inCh: int, squeeze: int, e1x1: int, e3x3: int) {
            this.inCh = inCh;
            this.squeezeCh = squeeze;
            this.e1Ch = e1x1;
            this.e3Ch = e3x3;
            this.squeeze = new BridgeConv2d(inCh, squeeze, 1, 1, 0, true);
            this.expand1 = new BridgeConv2d(squeeze, e1x1, 1, 1, 0, true);
            this.expand3 = new BridgeConv2d(squeeze, e3x3, 3, 1, 1, true);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var sr = squeeze.forwardRelu(x);
            var e1r = expand1.forwardRelu(sr.borrow());
            var e3r = expand3.forwardRelu(sr.borrow());
            return catBT2(e1r.borrow(), e3r.borrow(), 1);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            squeeze.collectParams(into);
            expand1.collectParams(into);
            expand3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // none
        proc setTraining(t: bool) { }                             // no BN/dropout
    }

    // SqueezeNet 1.1.
    //   cifar=true  -> 3x3/s1 stem (32x32 inputs, no early downsample in stem).
    //   cifar=false -> 3x3/s2 stem (224x224 ImageNet design).
    // After the stem: maxpool(3,2,0). Fire layout (1.1):
    //   fire(64,16,64,64), fire(128,16,64,64), maxpool;
    //   fire(128,32,128,128), fire(256,32,128,128), maxpool;
    //   fire(256,48,192,192), fire(384,48,192,192),
    //   fire(384,64,256,256), fire(512,64,256,256).
    // Classifier: dropout(0.5), conv1x1(512->numClasses,bias)+ReLU,
    //   globalavgpool(1,1), flatten -> [B, numClasses].

    class SqueezeNet {
        var numClasses: int;
        var cifar: bool;
        var dropoutP: real(64);
        var training: bool;
        var stemConv: owned BridgeConv2d;
        var fires: list(owned Fire?);
        var classConv: owned BridgeConv2d;

        proc init(numClasses: int = 10, cifar: bool = true,
                  dropoutP: real(64) = 0.5, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.dropoutP = dropoutP;
            this.training = training;
            if cifar then
                this.stemConv = new BridgeConv2d(3, 64, 3, 1, 1, true);
            else
                this.stemConv = new BridgeConv2d(3, 64, 3, 2, 1, true);
            this.fires = new list(owned Fire?);
            this.classConv = new BridgeConv2d(512, numClasses, 1, 1, 0, true);
            init this;
            // Fire modules in forward order (maxpools applied in forward()).
            this.fires.pushBack(new Fire(64, 16, 64, 64));     // 0
            this.fires.pushBack(new Fire(128, 16, 64, 64));    // 1
            this.fires.pushBack(new Fire(128, 32, 128, 128));  // 2
            this.fires.pushBack(new Fire(256, 32, 128, 128));  // 3
            this.fires.pushBack(new Fire(256, 48, 192, 192));  // 4
            this.fires.pushBack(new Fire(384, 48, 192, 192));  // 5
            this.fires.pushBack(new Fire(384, 64, 256, 256));  // 6
            this.fires.pushBack(new Fire(512, 64, 256, 256));  // 7
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = stemConv.forwardRelu(x);
            cur = maxPool2dBT(cur.borrow(), 3, 2, 0);
            cur = fires[0]!.forward(cur.borrow());
            cur = fires[1]!.forward(cur.borrow());
            cur = maxPool2dBT(cur.borrow(), 3, 2, 0);
            cur = fires[2]!.forward(cur.borrow());
            cur = fires[3]!.forward(cur.borrow());
            cur = maxPool2dBT(cur.borrow(), 3, 2, 0);
            cur = fires[4]!.forward(cur.borrow());
            cur = fires[5]!.forward(cur.borrow());
            cur = fires[6]!.forward(cur.borrow());
            cur = fires[7]!.forward(cur.borrow());
            var d = dropoutBT(cur.borrow(), dropoutP, training);
            var ccr = classConv.forwardRelu(d.borrow());
            var pooled = adaptiveAvgPool2dBT(ccr.borrow(), 1, 1);
            return flatten2dBT(pooled.borrow(), B);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            stemConv.collectParams(into);
            for i in 0..<fires.size do fires[i]!.collectParams(into);
            classConv.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            for i in 0..<fires.size do fires[i]!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            for i in 0..<fires.size do fires[i]!.setTraining(t);
        }
    }
}
