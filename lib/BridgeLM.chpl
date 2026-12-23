// Bridge-backed (libtorch) decoder-only GPT language model. Reuses
// BridgeMultiHeadAttention (isCausal=true), BridgeLinear, BridgeLayerNorm,
// BridgeEmbedding, BridgeDropout from BridgeLayers. Sinusoidal positional
// encoding is built with a Chapel `forall` and uploaded once as a no-grad
// tensor. forward(indices [B,L]) -> logits [B,L,vocab].

module BridgeLM {
    public use Bridge;
    public use BridgeLayers;
    use CTypes;
    use List;
    use Math;

    // Standard sinusoidal positional encoding table [maxLen, dModel].
    // PE[pos, 2i]   = sin(pos / 10000^(2i/dModel))
    // PE[pos, 2i+1] = cos(pos / 10000^(2i/dModel))
    proc sinusoidalPositionalEncoding(maxLen: int, dModel: int): owned BridgeTensor {
        var pe: [0..#(maxLen * dModel)] real(32);
        forall pos in 0..<maxLen {
            for i in 0..<dModel {
                const exponent = (2 * (i / 2)): real(64) / dModel: real(64);
                const divTerm = exp(-exponent * log(10000.0));
                const angle = pos: real(64) * divTerm;
                if i % 2 == 0 then pe[pos * dModel + i] = sin(angle): real(32);
                              else pe[pos * dModel + i] = cos(angle): real(32);
            }
        }
        var sizes: [0..#2] uint(32) = [maxLen: uint(32), dModel: uint(32)];
        return new BridgeTensor(bridgeFromBlobCopy(
            c_ptrToConst(pe): c_ptr(real(32)), c_ptrTo(sizes), 2: uint(32), false));
    }

    // Pre-LN causal decoder layer (decoder-only; no cross-attention):
    //   x = x + dropout(causal_self_attn(LN1(x)))
    //   x = x + dropout(linear2(relu(linear1(LN2(x)))))
    class BridgeGPTBlock {
        var dModel: int;
        var nHead: int;
        var dimFf: int;
        var dropoutP: real(64);
        var training: bool;
        var selfAttn: owned BridgeMultiHeadAttention;
        var linear1: owned BridgeLinear;
        var linear2: owned BridgeLinear;
        var norm1: owned BridgeLayerNorm;
        var norm2: owned BridgeLayerNorm;
        var drop: owned BridgeDropout;

        proc init(dModel: int, nHead: int, dimFf: int,
                  dropoutP: real(64) = 0.1, training: bool = true) {
            this.dModel = dModel;
            this.nHead = nHead;
            this.dimFf = dimFf;
            this.dropoutP = dropoutP;
            this.training = training;
            this.selfAttn = new BridgeMultiHeadAttention(dModel, nHead, dropoutP, /*isCausal=*/true);
            this.linear1 = new BridgeLinear(dModel, dimFf);
            this.linear2 = new BridgeLinear(dimFf, dModel);
            this.norm1 = new BridgeLayerNorm(dModel);
            this.norm2 = new BridgeLayerNorm(dModel);
            this.drop = new BridgeDropout(dropoutP, training);
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            var xn1 = norm1.forward(x);
            var attn = selfAttn.forward(xn1.borrow(), B, L);
            var ad = drop.forward(attn.borrow());
            var afterAttn = new BridgeTensor(Bridge.addTwoArrays(x.handle, ad.handle));

            var xn2 = norm2.forward(afterAttn.borrow());
            var h = linear1.forward(xn2.borrow());
            var hr = new BridgeTensor(Bridge.relu(h.handle));
            var ffn = linear2.forward(hr.borrow());
            var fd = drop.forward(ffn.borrow());
            return new BridgeTensor(Bridge.addTwoArrays(afterAttn.handle, fd.handle));
        }

        // Fused pre-LN path (see BridgeTransformerEncoderLayer.forwardFused).
        proc fusable(): bool do return FuseOps && (dropoutP == 0.0 || !drop.training);

        proc forwardFused(const ref s: borrowed BridgeTensor, const ref y: borrowed BridgeTensor,
                          nextNorm: borrowed BridgeLayerNorm, B: int, L: int,
                          ref sOut: bridge_tensor_t): owned BridgeTensor {
            var attn = selfAttn.forward(y, B, L, outBias=false);
            var s1h = nilHandle();
            var y2 = norm2.forwardAdd(s, attn.borrow(), selfAttn.outProj.bias.handle, s1h);
            var s1 = new BridgeTensor(s1h);
            var h = linear1.forwardRelu(y2.borrow());
            var f = linear2.forwardNoBias(h.borrow());
            return nextNorm.forwardAdd(s1.borrow(), f.borrow(), linear2.bias.handle, sOut);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            selfAttn.collectParams(into);
            norm1.collectParams(into);
            norm2.collectParams(into);
            linear1.collectParams(into);
            linear2.collectParams(into);
        }
        proc setTraining(t: bool) { this.training = t; this.drop.training = t; }
    }

    // BridgeGPT: token embedding + sinusoidal PE + N causal blocks + final LN
    // + linear head to vocab. forward(indices [B,L] int64) -> logits [B,L,vocab].
    class BridgeGPT {
        var vocabSize: int;
        var dModel: int;
        var nHead: int;
        var numLayers: int;
        var dimFf: int;
        var maxLen: int;
        var dropoutP: real(64);
        var training: bool;
        var tokEmb: owned BridgeEmbedding;
        var posEnc: owned BridgeTensor;     // [maxLen, dModel], no grad
        var layers: list(owned BridgeGPTBlock?);
        var finalNorm: owned BridgeLayerNorm;
        var head: owned BridgeLinear;

        proc init(vocabSize: int, dModel: int, nHead: int, numLayers: int,
                  dimFf: int, maxLen: int = 512, dropoutP: real(64) = 0.1,
                  training: bool = true) {
            this.vocabSize = vocabSize;
            this.dModel = dModel;
            this.nHead = nHead;
            this.numLayers = numLayers;
            this.dimFf = dimFf;
            this.maxLen = maxLen;
            this.dropoutP = dropoutP;
            this.training = training;
            this.tokEmb = new BridgeEmbedding(vocabSize, dModel);
            this.posEnc = sinusoidalPositionalEncoding(maxLen, dModel);
            this.layers = new list(owned BridgeGPTBlock?);
            this.finalNorm = new BridgeLayerNorm(dModel);
            this.head = new BridgeLinear(dModel, vocabSize);
            init this;
            for i in 0..#numLayers do
                this.layers.pushBack(new BridgeGPTBlock(dModel, nHead, dimFf, dropoutP, training));
        }

        proc nextNorm(i: int): borrowed BridgeLayerNorm {
            if i + 1 < numLayers then return layers[i + 1]!.norm1.borrow();
            return finalNorm.borrow();
        }

        proc forward(const ref indices: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            var emb = tokEmb.forward(indices);                       // [B, L, dModel]
            var peSlice = new BridgeTensor(bridgeSlice(posEnc.handle, 0, 0, L: int(64), 1)); // [L, dModel]
            var cur = new BridgeTensor(Bridge.addTwoArrays(emb.handle, peSlice.handle));     // broadcast
            if layers[0]!.fusable() {
                // Fused: block i's last residual add runs with block i+1's norm1
                // (or finalNorm) as one op.
                var y = layers[0]!.norm1.forward(cur.borrow());
                var sh = nilHandle();
                y = layers[0]!.forwardFused(cur.borrow(), y.borrow(), nextNorm(0), B, L, sh);
                var s = new BridgeTensor(sh);
                for i in 1..<numLayers {
                    var sh2 = nilHandle();
                    y = layers[i]!.forwardFused(s.borrow(), y.borrow(), nextNorm(i), B, L, sh2);
                    s = new BridgeTensor(sh2);
                }
                return head.forward(y.borrow());                     // [B, L, vocab]
            }
            for i in 0..<numLayers do
                cur = layers[i]!.forward(cur.borrow(), B, L);
            var normed = finalNorm.forward(cur.borrow());
            return head.forward(normed.borrow());                    // [B, L, vocab]
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            tokEmb.collectParams(into);
            for i in 0..<numLayers do layers[i]!.collectParams(into);
            finalNorm.collectParams(into);
            head.collectParams(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            for i in 0..<numLayers do layers[i]!.setTraining(t);
        }
    }
}
