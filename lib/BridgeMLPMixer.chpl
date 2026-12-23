// MLP-Mixer on the Bridge (libtorch) path. Follows the BridgeVision/BridgeZoo
// idiom exactly: explicit owned sub-layer fields, `list(owned MixerBlock?)` for
// the repeated mixer blocks, an explicit forward(x, B) producing logits
// [B, numClasses], and the standard collectParams/collectBuffers/setTraining
// trio. PyTorch counterpart (benchmarks/pytorch/models.py::MLPMixer) mirrors
// this layer-for-layer with plain torch.nn so named_parameters() counts match.
//
// Architecture (Tolstikhin et al., "MLP-Mixer: An all-MLP Architecture for
// Vision"):
//   patchConv: Conv2d(inCh, dModel, k=patch, stride=patch, pad=0, bias=true)
//     turns a [B, inCh, H, W] image into [B, dModel, gh, gw] non-overlapping
//     patch embeddings, where gh=gw=imgSize/patch and numPatches=(gh*gw).
//   reshape -> [B, dModel, numPatches] -> transpose(1,2) -> [B, numPatches, dModel].
//   numLayers x MixerBlock (each: token-mixing MLP across patches with a
//     residual, then channel-mixing MLP across dModel with a residual).
//   normf: LayerNorm(dModel).
//   global average pool over the patch dimension -> [B, dModel].
//   head: Linear(dModel, numClasses).
//
// A MixerBlock:
//   token mixing (mixes information across patches; Linear acts on numPatches):
//     n1 = norm1(x)                              // [B, numPatches, dModel]
//     t  = transpose(n1, 1, 2) + contiguous      // [B, dModel, numPatches]
//     t  = relu(fc1(t)); t = fc2(t)              // numPatches -> tokenHidden -> numPatches
//     t  = transpose(t, 1, 2) + contiguous       // [B, numPatches, dModel]
//     x  = x + t                                  // residual
//   channel mixing (mixes across dModel; Linear acts on dModel):
//     n2 = norm2(x)                              // [B, numPatches, dModel]
//     c  = relu(fc3(n2)); c = fc4(c)             // dModel -> channelHidden -> dModel
//     return x + c                                // residual

module BridgeMLPMixer {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    public use BridgeLM;
    use CTypes;
    use List;
    use Math;

    // MixerBlock: token-mixing MLP (norm1 + fc1/fc2 over patches) with a
    // residual, then channel-mixing MLP (norm2 + fc3/fc4 over dModel) with a
    // residual. All Linears have bias (matches torch.nn.Linear default).

    class MixerBlock {
        var numPatches: int;
        var dModel: int;
        var tokenHidden: int;
        var channelHidden: int;
        var training: bool;
        var norm1: owned BridgeLayerNorm;
        var fc1: owned BridgeLinear;
        var fc2: owned BridgeLinear;
        var norm2: owned BridgeLayerNorm;
        var fc3: owned BridgeLinear;
        var fc4: owned BridgeLinear;

        proc init(numPatches: int, dModel: int, tokenHidden: int,
                  channelHidden: int, training: bool = true) {
            this.numPatches = numPatches;
            this.dModel = dModel;
            this.tokenHidden = tokenHidden;
            this.channelHidden = channelHidden;
            this.training = training;
            this.norm1 = new BridgeLayerNorm(dModel);
            this.fc1 = new BridgeLinear(numPatches, tokenHidden);
            this.fc2 = new BridgeLinear(tokenHidden, numPatches);
            this.norm2 = new BridgeLayerNorm(dModel);
            this.fc3 = new BridgeLinear(dModel, channelHidden);
            this.fc4 = new BridgeLinear(channelHidden, dModel);
        }

        // x shape: [B, numPatches, dModel]
        proc forward(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            // token mixing (Linear acts on the patch dimension)
            var n1 = norm1.forward(x);                                   // [B, numPatches, dModel]
            var tT = new BridgeTensor(bridgeTranspose(n1.handle, 1, 2)); // [B, dModel, numPatches]
            var tC = new BridgeTensor(bridgeContiguous(tT.handle));
            var t1 = fc1.forward(tC.borrow());                           // [B, dModel, tokenHidden]
            var t1r = reluBT(t1.borrow());
            var t2 = fc2.forward(t1r.borrow());                         // [B, dModel, numPatches]
            var tBackT = new BridgeTensor(bridgeTranspose(t2.handle, 1, 2)); // [B, numPatches, dModel]
            var tBack = new BridgeTensor(bridgeContiguous(tBackT.handle));
            var afterToken = new BridgeTensor(Bridge.addTwoArrays(x.handle, tBack.handle));

            // channel mixing (Linear acts on dModel)
            var n2 = norm2.forward(afterToken.borrow());                // [B, numPatches, dModel]
            var c1 = fc3.forward(n2.borrow());                          // [B, numPatches, channelHidden]
            var c1r = reluBT(c1.borrow());
            var c2 = fc4.forward(c1r.borrow());                        // [B, numPatches, dModel]
            return new BridgeTensor(Bridge.addTwoArrays(afterToken.handle, c2.handle));
        }

        // Fused path: same math; both MLPs' first Linear runs as GEMM + one
        // bias+ReLU kernel, and both residual adds are fused into the LayerNorm
        // that follows (norm2, then the next block's norm1 / the final norm).
        // fc2's bias is along the patch dim, so it stays in fc2's GEMM.
        proc forwardFused(const ref s: borrowed BridgeTensor, const ref y: borrowed BridgeTensor,
                          nextNorm: borrowed BridgeLayerNorm, ref sOut: bridge_tensor_t): owned BridgeTensor {
            var tT = new BridgeTensor(bridgeTranspose(y.handle, 1, 2));
            var tC = new BridgeTensor(bridgeContiguous(tT.handle));
            var t1r = fc1.forwardRelu(tC.borrow());
            var t2 = fc2.forward(t1r.borrow());
            var tBackT = new BridgeTensor(bridgeTranspose(t2.handle, 1, 2));
            var tBack = new BridgeTensor(bridgeContiguous(tBackT.handle));
            var s1h = nilHandle();
            var y2 = norm2.forwardAdd(s, tBack.borrow(), nilHandle(), s1h);
            var s1 = new BridgeTensor(s1h);
            var c1r = fc3.forwardRelu(y2.borrow());
            var c2 = fc4.forwardNoBias(c1r.borrow());
            return nextNorm.forwardAdd(s1.borrow(), c2.borrow(), fc4.bias.handle, sOut);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            norm1.collectParams(into);
            fc1.collectParams(into);
            fc2.collectParams(into);
            norm2.collectParams(into);
            fc3.collectParams(into);
            fc4.collectParams(into);
        }
        proc setTraining(t: bool) { this.training = t; }
    }

    // MLPMixer: patch-embedding conv + N MixerBlocks + final LayerNorm +
    // global average pool over patches + linear head to numClasses.

    class MLPMixer {
        var imgSize: int;
        var patch: int;
        var inCh: int;
        var dModel: int;
        var numLayers: int;
        var tokenHidden: int;
        var channelHidden: int;
        var numClasses: int;
        var numPatches: int;
        var training: bool;
        var patchConv: owned BridgeConv2d;
        var blocks: list(owned MixerBlock?);
        var normf: owned BridgeLayerNorm;
        var head: owned BridgeLinear;

        proc init(imgSize: int = 32, patch: int = 4, inCh: int = 3,
                  dModel: int = 256, numLayers: int = 8, tokenHidden: int = 128,
                  channelHidden: int = 512, numClasses: int = 10,
                  training: bool = true) {
            this.imgSize = imgSize;
            this.patch = patch;
            this.inCh = inCh;
            this.dModel = dModel;
            this.numLayers = numLayers;
            this.tokenHidden = tokenHidden;
            this.channelHidden = channelHidden;
            this.numClasses = numClasses;
            this.numPatches = (imgSize / patch) * (imgSize / patch);
            this.training = training;
            // patch embedding: non-overlapping patches via stride==kernel==patch.
            this.patchConv = new BridgeConv2d(inCh, dModel, patch, patch, 0, true);
            this.blocks = new list(owned MixerBlock?);
            this.normf = new BridgeLayerNorm(dModel);
            this.head = new BridgeLinear(dModel, numClasses);
            init this;
            for i in 0..#numLayers do
                this.blocks.pushBack(
                    new MixerBlock(this.numPatches, dModel, tokenHidden, channelHidden, training));
        }

        // LayerNorm after block i: block i+1's norm1, or normf after the last block.
        proc nextNorm(i: int): borrowed BridgeLayerNorm {
            if i + 1 < numLayers then return blocks[i + 1]!.norm1.borrow();
            return normf.borrow();
        }

        // x shape: [B, inCh, imgSize, imgSize]
        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            // patch embed -> [B, dModel, gh, gw]
            var pe = patchConv.forward(x);
            // -> [B, dModel, numPatches]
            var peFlatShape = shapeToInt64((B, dModel, numPatches));
            var peFlat = new BridgeTensor(
                bridgeReshape(pe.handle, c_ptrTo(peFlatShape), 3: uint(32)));
            // -> [B, numPatches, dModel]
            var seqT = new BridgeTensor(bridgeTranspose(peFlat.handle, 1, 2));
            var cur = new BridgeTensor(bridgeContiguous(seqT.handle));

            if FuseOps {
                var y = blocks[0]!.norm1.forward(cur.borrow());
                var sh = nilHandle();
                y = blocks[0]!.forwardFused(cur.borrow(), y.borrow(), nextNorm(0), sh);
                var s = new BridgeTensor(sh);
                for i in 1..<numLayers {
                    var sh2 = nilHandle();
                    y = blocks[i]!.forwardFused(s.borrow(), y.borrow(), nextNorm(i), sh2);
                    s = new BridgeTensor(sh2);
                }
                cur = y;                                                // = normf(s), [B, numPatches, dModel]
            } else {
                for i in 0..<numLayers do
                    cur = blocks[i]!.forward(cur.borrow());

                cur = normf.forward(cur.borrow());                      // [B, numPatches, dModel]
            }

            // global average pool over the patch dimension -> [B, dModel]:
            // transpose to [B, dModel, numPatches], reshape to [B, dModel, numPatches, 1],
            // adaptiveAvgPool2d(.,1,1) -> [B, dModel, 1, 1], flatten -> [B, dModel].
            var poolT = new BridgeTensor(bridgeTranspose(cur.handle, 1, 2)); // [B, dModel, numPatches]
            var poolC = new BridgeTensor(bridgeContiguous(poolT.handle));
            var pool4Shape = shapeToInt64((B, dModel, numPatches, 1));
            var pool4 = new BridgeTensor(
                bridgeReshape(poolC.handle, c_ptrTo(pool4Shape), 4: uint(32)));
            var pooled = adaptiveAvgPool2dBT(pool4.borrow(), 1, 1);     // [B, dModel, 1, 1]
            var flat = flatten2dBT(pooled.borrow(), B);                // [B, dModel]

            return head.forward(flat.borrow());                        // [B, numClasses]
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            patchConv.collectParams(into);
            for i in 0..<numLayers do blocks[i]!.collectParams(into);
            normf.collectParams(into);
            head.collectParams(into);
        }
        proc collectBuffers(ref into: list(bridge_tensor_t)) { }  // none
        proc setTraining(t: bool) {
            this.training = t;
            for i in 0..<numLayers do blocks[i]!.setTraining(t);
        }
    }
}
