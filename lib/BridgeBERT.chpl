// BERT-style bidirectional encoder LM on the libtorch bridge. Mirrors BridgeGPT
// (token embedding + sinusoidal positional encoding + N transformer blocks +
// final LayerNorm + Linear head to vocab), but uses the non-causal
// BridgeTransformerEncoder (bidirectional self-attention, isCausal=false).
//
// forward(indices [B,L] int64) -> logits [B,L,vocab].
//
// PyTorch counterpart (benchmarks/pytorch/models.py::BERT) mirrors this layer
// for layer so named_parameters() counts match.

module BridgeBERT {
    public use Bridge;
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    public use BridgeLM;
    use CTypes;
    use List;
    use Math;

    // BERT: token embedding + sinusoidal PE + bidirectional transformer
    // encoder (N pre-LN layers + the encoder's own final LN) + an extra final
    // LayerNorm + linear head to vocab.
    // forward(indices [B,L] int64) -> logits [B,L,vocab].
    class BERT {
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
        var encoder: owned BridgeTransformerEncoder;
        var finalNorm: owned BridgeLayerNorm;
        var head: owned BridgeLinear;

        proc init(vocabSize: int, dModel: int, nHead: int, numLayers: int,
                  dimFf: int, maxLen: int = 512, dropoutP: real(64) = 0.0,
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
            this.encoder = new BridgeTransformerEncoder(dModel, nHead, numLayers,
                                                        dimFf, dropoutP, training);
            this.finalNorm = new BridgeLayerNorm(dModel);
            this.head = new BridgeLinear(dModel, vocabSize);
            init this;
        }

        proc forward(const ref indices: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            var e = tokEmb.forward(indices);                        // [B, L, dModel]
            var peSlice = new BridgeTensor(bridgeSlice(posEnc.handle, 0, 0, L: int(64), 1)); // [L, dModel]
            var cur = new BridgeTensor(Bridge.addTwoArrays(e.handle, peSlice.handle));       // broadcast
            cur = encoder.forward(cur.borrow(), B, L);             // [B, L, dModel], bidirectional
            cur = finalNorm.forward(cur.borrow());
            return head.forward(cur.borrow());                     // [B, L, vocab]
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            tokEmb.collectParams(into);
            encoder.collectParams(into);
            finalNorm.collectParams(into);
            head.collectParams(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            for i in 0..<numLayers {
                encoder.layers[i]!.training = t;
                encoder.layers[i]!.dropout.training = t;
            }
        }
    }
}
