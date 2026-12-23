// Network-in-Network (NiN) on the Bridge (libtorch) path. Follows the
// BridgeVision/BridgeZoo idiom exactly: explicit owned sub-layer fields, an
// explicit forward(x, B) producing logits [B, numClasses], and the standard
// collectParams/collectBuffers/setTraining trio. NiN has no final Linear: the
// last 1x1 conv to numClasses followed by global average pooling is the
// classifier. PyTorch counterpart mirrors this layer-for-layer (plain torch.nn).
//
// An "NiN block" = conv(in,out,k,stride,pad, bias=true) + ReLU, then
// conv1x1(out,out, bias=true) + ReLU, then conv1x1(out,out, bias=true) + ReLU.
//
// CIFAR (cifar=true, 3x32x32):
//   ninBlock(3,192,5,1,2) -> maxpool(3,2,1) -> dropout(0.5)
//   ninBlock(192,192,5,1,2) -> maxpool(3,2,1) -> dropout(0.5)
//   ninBlock(192,classes,3,1,1) -> globalAvgPool(1,1) -> flatten -> [B,classes]
//
// ImageNet (cifar=false, 3x224x224): classic AlexNet-style NiN stem,
//   ninBlock(3,96,11,4,0) -> maxpool(3,2,0) -> dropout(0.5)
//   ninBlock(96,256,5,1,2) -> maxpool(3,2,0) -> dropout(0.5)
//   ninBlock(256,384,3,1,1) -> maxpool(3,2,0) -> dropout(0.5)
//   ninBlock(384,classes,3,1,1) -> globalAvgPool(1,1) -> flatten -> [B,classes]

module BridgeNiN {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    use CTypes;
    use List;
    use Math;

    // NiNBlock: conv(in,out,k,stride,pad)+ReLU, conv1x1(out,out)+ReLU,
    // conv1x1(out,out)+ReLU. All convs have bias (matches torch idiom).

    class NiNBlock {
        var inCh: int;
        var outCh: int;
        var conv1: owned BridgeConv2d;
        var conv2: owned BridgeConv2d;
        var conv3: owned BridgeConv2d;

        proc init(inCh: int, outCh: int, k: int, stride: int, padding: int) {
            this.inCh = inCh;
            this.outCh = outCh;
            this.conv1 = new BridgeConv2d(inCh, outCh, k, stride, padding, true);
            this.conv2 = new BridgeConv2d(outCh, outCh, 1, 1, 0, true);
            this.conv3 = new BridgeConv2d(outCh, outCh, 1, 1, 0, true);
        }

        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            var r1 = conv1.forwardRelu(x);
            var r2 = conv2.forwardRelu(r1.borrow());
            return conv3.forwardRelu(r2.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            conv1.collectParams(into);
            conv2.collectParams(into);
            conv3.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // no BN
        proc setTraining(t: bool) { }                              // no BN
    }

    // NiN. cifar=true -> 3-block CIFAR design (32x32 inputs).
    //      cifar=false -> 4-block AlexNet-style NiN (224x224 inputs).
    // The final NiN block's last 1x1 conv outputs `numClasses` channels;
    // global average pool + flatten yields the logits.

    class NiN {
        var numClasses: int;
        var cifar: bool;
        var dropoutP: real(64);
        var training: bool;
        var blocks: list(owned NiNBlock?);

        proc init(numClasses: int = 10, cifar: bool = true,
                  dropoutP: real(64) = 0.5, training: bool = true) {
            this.numClasses = numClasses;
            this.cifar = cifar;
            this.dropoutP = dropoutP;
            this.training = training;
            this.blocks = new list(owned NiNBlock?);
            init this;
            if cifar {
                this.blocks.pushBack(new NiNBlock(3, 192, 5, 1, 2));
                this.blocks.pushBack(new NiNBlock(192, 192, 5, 1, 2));
                this.blocks.pushBack(new NiNBlock(192, numClasses, 3, 1, 1));
            } else {
                this.blocks.pushBack(new NiNBlock(3, 96, 11, 4, 0));
                this.blocks.pushBack(new NiNBlock(96, 256, 5, 1, 2));
                this.blocks.pushBack(new NiNBlock(256, 384, 3, 1, 1));
                this.blocks.pushBack(new NiNBlock(384, numClasses, 3, 1, 1));
            }
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            // CIFAR: maxpool/dropout after each of the first two blocks, none
            // after the final classifier block (only global avg pool).
            // ImageNet: maxpool/dropout after each of the first three blocks.
            const numStages = blocks.size;
            var cur = blocks[0]!.forward(x);
            cur = maxPool2dBT(cur.borrow(), 3, 2, if cifar then 1 else 0);
            cur = dropoutBT(cur.borrow(), dropoutP, training);
            for i in 1..<(numStages - 1) {
                cur = blocks[i]!.forward(cur.borrow());
                cur = maxPool2dBT(cur.borrow(), 3, 2, if cifar then 1 else 0);
                cur = dropoutBT(cur.borrow(), dropoutP, training);
            }
            // Final classifier block (outputs numClasses channels).
            cur = blocks[numStages - 1]!.forward(cur.borrow());
            var pooled = adaptiveAvgPool2dBT(cur.borrow(), 1, 1);
            return flatten2dBT(pooled.borrow(), B);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            for i in 0..<blocks.size do blocks[i]!.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) {
            for i in 0..<blocks.size do blocks[i]!.collectBuffers(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            for i in 0..<blocks.size do blocks[i]!.setTraining(t);
        }
    }
}
