// Bridge-backed (libtorch / cuDNN) recurrent layers.
// BridgeLSTM / BridgeGRU wrap at::lstm / at::gru with the flat cuDNN-order
// parameter list, so PyTorch nn.LSTM/nn.GRU and ChAI run the identical kernel
// and share weights 1:1 (parity). A small Embedding->RNN->Linear char LM is
// provided for next-token prediction.

module BridgeRNN {
    public use Bridge;
    public use BridgeLayers;
    use CTypes;
    use List;
    use Math;

    proc _rnnUniform2d(rows: int, cols: int, lo: real(64), hi: real(64)): owned BridgeTensor {
        var sizes: [0..#2] uint(32) = [rows: uint(32), cols: uint(32)];
        return new BridgeTensor(bridgeUniform(c_ptrTo(sizes), 2: uint(32), lo, hi, true));
    }
    proc _rnnUniform1d(n: int, lo: real(64), hi: real(64)): owned BridgeTensor {
        var sizes: [0..#1] uint(32) = [n: uint(32)];
        return new BridgeTensor(bridgeUniform(c_ptrTo(sizes), 1: uint(32), lo, hi, true));
    }
    proc _rnnZeros3(a: int, b: int, c: int): owned BridgeTensor {
        var sizes: [0..#3] uint(32) = [a: uint(32), b: uint(32), c: uint(32)];
        return new BridgeTensor(bridgeZeros(c_ptrTo(sizes), 3: uint(32), false));
    }

    // BridgeLSTM. Param list per layer k (cuDNN order, has_biases=true):
    // weight_ih_l{k} [4H, in], weight_hh_l{k} [4H, H], bias_ih_l{k} [4H], bias_hh_l{k} [4H]
    // Output is [B, L, H] (batch_first=true).
    class BridgeLSTM {
        var inputSize: int;
        var hiddenSize: int;
        var numLayers: int;
        var bias: bool;
        var batchFirst: bool;
        var training: bool;
        var params: list(owned BridgeTensor);

        proc init(inputSize: int, hiddenSize: int, numLayers: int = 1,
                  bias: bool = true, batchFirst: bool = true, training: bool = true) {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.numLayers = numLayers;
            this.bias = bias;
            this.batchFirst = batchFirst;
            this.training = training;
            this.params = new list(owned BridgeTensor);
            init this;
            const k = 1.0 / sqrt(hiddenSize: real(64));
            const g = 4 * hiddenSize;
            for layer in 0..<numLayers {
                const layerIn = if layer == 0 then inputSize else hiddenSize;
                params.pushBack(_rnnUniform2d(g, layerIn, -k, k));
                params.pushBack(_rnnUniform2d(g, hiddenSize, -k, k));
                if bias {
                    params.pushBack(_rnnUniform1d(g, -k, k));
                    params.pushBack(_rnnUniform1d(g, -k, k));
                }
            }
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var h0 = _rnnZeros3(numLayers, B, hiddenSize);
            var c0 = _rnnZeros3(numLayers, B, hiddenSize);
            var ph: [0..#params.size] bridge_tensor_t;
            for i in 0..#params.size do ph[i] = params[i].handle;
            var res = bridgeLstm(x.handle, h0.handle, c0.handle,
                                 c_ptrTo(ph), params.size: uint(32),
                                 bias, numLayers: int(64), 0.0, training, false, batchFirst);
            var hn = new BridgeTensor(res.hn); // freed at scope end
            var cn = new BridgeTensor(res.cn);
            return new BridgeTensor(res.output);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            for i in 0..#params.size do into.pushBack(params[i].handle);
        }
        proc setTraining(t: bool) { this.training = t; }
    }

    // BridgeGRU. Param list per layer (cuDNN order): [w_ih (3H,in), w_hh (3H,H),
    // b_ih (3H), b_hh (3H)]. No cell state.
    class BridgeGRU {
        var inputSize: int;
        var hiddenSize: int;
        var numLayers: int;
        var bias: bool;
        var batchFirst: bool;
        var training: bool;
        var params: list(owned BridgeTensor);

        proc init(inputSize: int, hiddenSize: int, numLayers: int = 1,
                  bias: bool = true, batchFirst: bool = true, training: bool = true) {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.numLayers = numLayers;
            this.bias = bias;
            this.batchFirst = batchFirst;
            this.training = training;
            this.params = new list(owned BridgeTensor);
            init this;
            const k = 1.0 / sqrt(hiddenSize: real(64));
            const g = 3 * hiddenSize;
            for layer in 0..<numLayers {
                const layerIn = if layer == 0 then inputSize else hiddenSize;
                params.pushBack(_rnnUniform2d(g, layerIn, -k, k));
                params.pushBack(_rnnUniform2d(g, hiddenSize, -k, k));
                if bias {
                    params.pushBack(_rnnUniform1d(g, -k, k));
                    params.pushBack(_rnnUniform1d(g, -k, k));
                }
            }
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var h0 = _rnnZeros3(numLayers, B, hiddenSize);
            var ph: [0..#params.size] bridge_tensor_t;
            for i in 0..#params.size do ph[i] = params[i].handle;
            var res = bridgeGru(x.handle, h0.handle,
                                c_ptrTo(ph), params.size: uint(32),
                                bias, numLayers: int(64), 0.0, training, false, batchFirst);
            var hn = new BridgeTensor(res.hn);
            return new BridgeTensor(res.output);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            for i in 0..#params.size do into.pushBack(params[i].handle);
        }
        proc setTraining(t: bool) { this.training = t; }
    }

    // BridgeRNNLM: Embedding -> {LSTM | GRU} -> Linear(hidden, vocab).
    // forward(indices [B,L] int64) -> logits [B,L,vocab].
    class BridgeRNNLM {
        var vocabSize: int;
        var embDim: int;
        var hiddenSize: int;
        var numLayers: int;
        var useGru: bool;
        var training: bool;
        var emb: owned BridgeEmbedding;
        var lstm: owned BridgeLSTM?;
        var gru: owned BridgeGRU?;
        var head: owned BridgeLinear;

        proc init(vocabSize: int, embDim: int, hiddenSize: int, numLayers: int = 1,
                  useGru: bool = false, training: bool = true) {
            this.vocabSize = vocabSize;
            this.embDim = embDim;
            this.hiddenSize = hiddenSize;
            this.numLayers = numLayers;
            this.useGru = useGru;
            this.training = training;
            this.emb = new BridgeEmbedding(vocabSize, embDim);
            // Fields must be initialized in declaration order (lstm before gru).
            if useGru {
                this.lstm = nil;
                this.gru = new BridgeGRU(embDim, hiddenSize, numLayers, true, true, training);
            } else {
                this.lstm = new BridgeLSTM(embDim, hiddenSize, numLayers, true, true, training);
                this.gru = nil;
            }
            this.head = new BridgeLinear(hiddenSize, vocabSize);
        }

        proc rnnForward(const ref e: borrowed BridgeTensor, B: int): owned BridgeTensor {
            if useGru then return gru!.forward(e, B);
            return lstm!.forward(e, B);
        }

        proc forward(const ref indices: borrowed BridgeTensor, B: int): owned BridgeTensor {
            var e = emb.forward(indices);
            var seq = rnnForward(e.borrow(), B);
            return head.forward(seq.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            emb.collectParams(into);
            if useGru then gru!.collectParams(into);
                      else lstm!.collectParams(into);
            head.collectParams(into);
        }
        proc setTraining(t: bool) {
            this.training = t;
            if useGru then gru!.setTraining(t);
                      else lstm!.setTraining(t);
        }
    }
}
