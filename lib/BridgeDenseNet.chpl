// DenseNet-121 on the libtorch bridge, reusing the BridgeVision/BridgeZoo idiom
// (explicit fields + explicit forward, list(owned X?) for repeated blocks,
// helper ops from BridgeVision/BridgeZoo).
//
// DenseNet-121: growth rate k=32, block config [6,12,24,16], compression 0.5.
//   Stem (cifar=true): conv(3,64,3,1,1,false)+BN+ReLU (no maxpool, 32x32 input).
//          (cifar=false): conv(3,64,7,2,3,false)+BN+ReLU + maxpool(3,2,1).
//   DenseLayer (bottleneck): BN+ReLU+conv1x1(in->4k,bias false)+
//                            BN+ReLU+conv3x3(4k->k,pad1,bias false);
//                            output = concat(input, new-features) along dim=1.
//   DenseBlock(numLayers): apply numLayers DenseLayers, channels grow by k each.
//   Transition: BN+ReLU+conv1x1(in->in/2,bias false)+avgpool(2,2,0).
//               Applied after blocks 1,2,3 (not after the last).
//   Head: final BN+ReLU, globalavgpool(1,1), flatten, Linear(finalCh,classes).
// The PyTorch counterpart (benchmarks/pytorch/models.py: DenseNet121) mirrors
// this layer-for-layer so named_parameters() ordering / counts match.

module BridgeDenseNet {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    use CTypes;
    use List;
    use Math;

    // DenseLayer (bottleneck): BN-ReLU-conv1x1(in->4k) - BN-ReLU-conv3x3(4k->k).
    // forward returns concat(input, new-features) along channel dim=1.

    class DenseLayer {
        var inCh: int;
        var growth: int;
        var bn1: owned BridgeBatchNorm2d;
        var conv1: owned BridgeConv2d;
        var bn2: owned BridgeBatchNorm2d;
        var conv2: owned BridgeConv2d;

        proc init(inCh: int, growth: int) {
            this.inCh = inCh;
            this.growth = growth;
            const inter = 4 * growth;
            this.bn1 = new BridgeBatchNorm2d(inCh);
            this.conv1 = new BridgeConv2d(inCh, inter, 1, 1, 0, false);
            this.bn2 = new BridgeBatchNorm2d(inter);
            this.conv2 = new BridgeConv2d(inter, growth, 3, 1, 1, false);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var r1 = bn1.forwardRelu(x);
            var c1 = conv1.forward(r1.borrow());
            var r2 = bn2.forwardRelu(c1.borrow());
            var c2 = conv2.forward(r2.borrow());
            // Fused: the concatenation hands its gradient of x to bn1, which adds
            // it in its backward pass (no separate gradient-accumulation add).
            if FuseOps then return new BridgeTensor(bridgeCatSide(x.handle, c2.handle));
            return catBT2(x, c2.borrow(), 1);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            bn1.collectParams(into); conv1.collectParams(into);
            bn2.collectParams(into); conv2.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn1.collectBuffers(into); bn2.collectBuffers(into);
        }
        proc setTraining(t: bool) { bn1.setTraining(t); bn2.setTraining(t); }
    }

    // Transition: BN-ReLU-conv1x1(in->in/2) - avgpool(2,2,0).

    class Transition {
        var inCh: int;
        var outCh: int;
        var bn: owned BridgeBatchNorm2d;
        var conv: owned BridgeConv2d;

        proc init(inCh: int, outCh: int) {
            this.inCh = inCh;
            this.outCh = outCh;
            this.bn = new BridgeBatchNorm2d(inCh);
            this.conv = new BridgeConv2d(inCh, outCh, 1, 1, 0, false);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var r = bn.forwardRelu(x);
            var c = conv.forward(r.borrow());
            if FuseOps then return new BridgeTensor(bridgeAvgPool2x2(c.handle));  // NHWC kernels
            return avgPool2dBT(c.borrow(), 2, 2, 0);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            bn.collectParams(into); conv.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            bn.collectBuffers(into);
        }
        proc setTraining(t: bool) { bn.setTraining(t); }
    }

    // DenseNet121. cifar=true -> 3x3/s1 stem + no maxpool (32x32 inputs).
    //              cifar=false -> 7x7/s2 stem + 3x3/s2 maxpool (224x224 inputs).
    // Channel bookkeeping (k=32, blocks [6,12,24,16], compression 0.5):
    //   stem 64
    //   block1: 64  -> 64 + 6*32  = 256 ; trans1 256 -> 128
    //   block2: 128 -> 128 + 12*32 = 512 ; trans2 512 -> 256
    //   block3: 256 -> 256 + 24*32 = 1024; trans3 1024 -> 512
    //   block4: 512 -> 512 + 16*32 = 1024 (final), Linear(1024, classes)
    // DenseLayers stored flat in `layers` (60 total); per-block layer counts in
    // `blockCfg`; transitions in `transitions` (3 of them).

    class DenseNet121 {
        var numClasses: int;
        var cifar: bool;
        var training: bool;
        var growth: int;
        var stemConv: owned BridgeConv2d;
        var stemBn: owned BridgeBatchNorm2d;
        var blockCfg: list(int);
        var layers: list(owned DenseLayer?);
        var transitions: list(owned Transition?);
        var finalBn: owned BridgeBatchNorm2d;
        var fc: owned BridgeLinear;

        proc init(numClasses: int = 10, cifar: bool = true, training: bool = true) {
            const k = 32;
            // Replay the channel arithmetic so finalBn/fc are sized correctly.
            var cfg = [6, 12, 24, 16];
            var ch = 64;
            for bi in 0..<4 {
                ch += cfg[bi] * k;          // grow through the block
                if bi < 3 then ch = ch / 2; // compression at transition (0.5)
            }
            const finalCh = ch;             // 1024

            this.numClasses = numClasses;
            this.cifar = cifar;
            this.training = training;
            this.growth = k;
            if cifar then
                this.stemConv = new BridgeConv2d(3, 64, 3, 1, 1, false);
            else
                this.stemConv = new BridgeConv2d(3, 64, 7, 2, 3, false);
            this.stemBn = new BridgeBatchNorm2d(64);
            this.blockCfg = new list(int);
            this.layers = new list(owned DenseLayer?);
            this.transitions = new list(owned Transition?);
            this.finalBn = new BridgeBatchNorm2d(finalCh);
            this.fc = new BridgeLinear(finalCh, numClasses);
            init this;

            for v in [6, 12, 24, 16] do this.blockCfg.pushBack(v);
            var inCh = 64;
            for bi in 0..<this.blockCfg.size {
                const numLayers = this.blockCfg[bi];
                for li in 0..<numLayers {
                    this.layers.pushBack(new DenseLayer(inCh, this.growth));
                    inCh += this.growth;
                }
                if bi < this.blockCfg.size - 1 {
                    const outCh = inCh / 2;
                    this.transitions.pushBack(new Transition(inCh, outCh));
                    inCh = outCh;
                }
            }
        }

        proc stem(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var c = stemConv.forward(x);
            var r = stemBn.forwardRelu(c.borrow());
            if cifar then return r;
            return maxPool2dBT(r.borrow(), 3, 2, 1);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var cur = stem(x);
            var li = 0;                     // running index into flat `layers`
            for bi in 0..<blockCfg.size {
                const numLayers = blockCfg[bi];
                for j in 0..<numLayers {
                    cur = layers[li]!.forward(cur.borrow());
                    li += 1;
                }
                if bi < blockCfg.size - 1 then
                    cur = transitions[bi]!.forward(cur.borrow());
            }
            var fr = finalBn.forwardRelu(cur.borrow());
            var pooled = adaptiveAvgPool2dBT(fr.borrow(), 1, 1);
            var flat = flatten2dBT(pooled.borrow(), B);
            return fc.forward(flat.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            stemConv.collectParams(into); stemBn.collectParams(into);
            var li = 0;
            for bi in 0..<blockCfg.size {
                const numLayers = blockCfg[bi];
                for j in 0..<numLayers {
                    layers[li]!.collectParams(into);
                    li += 1;
                }
                if bi < blockCfg.size - 1 then transitions[bi]!.collectParams(into);
            }
            finalBn.collectParams(into);
            fc.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            stemBn.collectBuffers(into);
            var li = 0;
            for bi in 0..<blockCfg.size {
                const numLayers = blockCfg[bi];
                for j in 0..<numLayers {
                    layers[li]!.collectBuffers(into);
                    li += 1;
                }
                if bi < blockCfg.size - 1 then transitions[bi]!.collectBuffers(into);
            }
            finalBn.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            stemBn.setTraining(t);
            for i in 0..<layers.size do layers[i]!.setTraining(t);
            for i in 0..<transitions.size do transitions[i]!.setTraining(t);
            finalBn.setTraining(t);
        }
    }
}
