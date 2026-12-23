// Vision Transformer (ViT) on the Bridge (libtorch) path. Follows the
// BridgeVision/BridgeZoo/BridgeLM idiom: explicit owned fields in declaration
// order, `init this;` before any list pushBack, helper procs returning owned
// BridgeTensor, residual/positional adds via Bridge.addTwoArrays.
//
// Architecture (no CLS token; global avg pool over patches to avoid batch-expand):
//   patchify:  Conv2d(inCh, dModel, k=patch, stride=patch) -> [B, dModel, gh, gw]
//   flatten:   reshape [B, dModel, numPatches] -> transpose(1,2) -> [B, numPatches, dModel]
//   pos:       + learnable [numPatches, dModel] (broadcasts over batch)
//   encoder:   BridgeTransformerEncoder(dModel, nHead, numLayers, dimFf) (pre-LN)
//   normf:     final LayerNorm
//   pool:      global avg pool over patch dim -> [B, dModel]
//   head:      Linear(dModel, numClasses)
//
// PyTorch counterpart (benchmarks/pytorch/models.py::ViT) mirrors this layer for
// layer. BridgeTransformerEncoderLayer is pre-LN with 4 attn linears +
// 2 FFN linears + 2 LayerNorms, plus the encoder's own finalNorm.

module BridgeViT {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    public use BridgeLM;
    use CTypes;
    use List;
    use Math;

    // Learnable positional embedding factory: [numPatches, dModel], requires_grad=true.
    proc _posParam(numPatches: int, dModel: int): owned BridgeTensor {
        var sizes: [0..#2] uint(32) = [numPatches: uint(32), dModel: uint(32)];
        return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), true));
    }

    class ViT {
        var imgSize: int;
        var patch: int;
        var inCh: int;
        var dModel: int;
        var nHead: int;
        var numLayers: int;
        var dimFf: int;
        var numClasses: int;
        var numPatches: int;
        var grid: int;              // gh == gw == imgSize/patch
        var training: bool;
        var patchConv: owned BridgeConv2d;
        var pos: owned BridgeTensor;     // [numPatches, dModel], learnable
        var encoder: owned BridgeTransformerEncoder;
        var normf: owned BridgeLayerNorm;
        var head: owned BridgeLinear;

        proc init(imgSize: int = 32, patch: int = 4, inCh: int = 3,
                  dModel: int = 192, nHead: int = 6, numLayers: int = 6,
                  dimFf: int = 384, numClasses: int = 10, training: bool = true) {
            const g = imgSize / patch;
            this.imgSize = imgSize;
            this.patch = patch;
            this.inCh = inCh;
            this.dModel = dModel;
            this.nHead = nHead;
            this.numLayers = numLayers;
            this.dimFf = dimFf;
            this.numClasses = numClasses;
            this.numPatches = g * g;
            this.grid = g;
            this.training = training;
            // patch embedding: non-overlapping conv (k=stride=patch), with bias.
            this.patchConv = new BridgeConv2d(inCh, dModel, patch, patch, 0, true);
            this.pos = _posParam(g * g, dModel);
            this.encoder = new BridgeTransformerEncoder(dModel, nHead, numLayers, dimFf, 0.0, training);
            this.normf = new BridgeLayerNorm(dModel);
            this.head = new BridgeLinear(dModel, numClasses);
            init this;
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            // patchify: [B, inCh, imgSize, imgSize] -> [B, dModel, grid, grid]
            var c = patchConv.forward(x);
            // flatten spatial: [B, dModel, grid, grid] -> [B, dModel, numPatches]
            var flatShape = shapeToInt64((B, dModel, numPatches));
            var flat = new BridgeTensor(bridgeReshape(
                c.handle, c_ptrTo(flatShape), 3: uint(32)));
            // -> [B, numPatches, dModel]
            var tokensT = new BridgeTensor(bridgeTranspose(flat.handle, 1, 2));
            var tokens = new BridgeTensor(bridgeContiguous(tokensT.handle));
            // add positional embedding [numPatches, dModel] (broadcasts over batch)
            var posed = new BridgeTensor(Bridge.addTwoArrays(tokens.handle, pos.handle));
            // transformer encoder (pre-LN) + final norm
            var enc = encoder.forward(posed.borrow(), B, numPatches);
            var normed = normf.forward(enc.borrow());
            // global avg pool over patch dim: [B, numPatches, dModel] -> [B, dModel]
            // transpose to [B, dModel, numPatches], reshape [B, dModel, numPatches, 1],
            // adaptiveAvgPool2d(.,1,1) -> [B, dModel, 1, 1], flatten -> [B, dModel].
            var ncT = new BridgeTensor(bridgeTranspose(normed.handle, 1, 2));
            var nc = new BridgeTensor(bridgeContiguous(ncT.handle));
            var pool4Shape = shapeToInt64((B, dModel, numPatches, 1));
            var nc4 = new BridgeTensor(bridgeReshape(
                nc.handle, c_ptrTo(pool4Shape), 4: uint(32)));
            var pooled4 = adaptiveAvgPool2dBT(nc4.borrow(), 1, 1);
            var pooled = flatten2dBT(pooled4.borrow(), B);
            return head.forward(pooled.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            patchConv.collectParams(into);
            into.pushBack(pos.handle);
            encoder.collectParams(into);
            normf.collectParams(into);
            head.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // none
        proc setTraining(t: bool) { this.training = t; }
    }
}
