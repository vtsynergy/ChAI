// Chapel-side transformer layer classes built on top of the Bridge
// primitives. Each layer holds its parameters as owned BridgeTensors with
// requires_grad=true, and every forward op routes directly through libtorch
// via Bridge.*.
//
// Use pattern:
//   var model = new BridgeTransformerEncoderLayer(dModel=64, nHead=4, dimFf=256);
//   var params = collectParamsArray(model);
//   var opt = new Adam(params, lr=1e-3);
//   for epoch in 1..N {
//     opt.zeroGrad();
//     var out = model.forward(input, B, L);
//     var loss = mseLoss(out, target);
//     loss.backward();
//     opt.step();
//   }

module BridgeLayers {
    public use Bridge;
    public import Bridge;  // re-export Bridge module name for callers
    use CTypes;
    use List;
    use Math;

    // Helpers

    // Convert a Chapel tuple shape -> heap-friendly uint32 array (returns by value).
    proc shapeToSizes(shape: ?dim*int): [0..#dim] uint(32) {
        var sizes: [0..#dim] uint(32);
        for i in 0..#dim do sizes[i] = shape(i): uint(32);
        return sizes;
    }

    // Convert a Chapel tuple to int64 array (used by reshape, view, permute).
    proc shapeToInt64(shape: ?dim*int): [0..#dim] int(64) {
        var sizes: [0..#dim] int(64);
        for i in 0..#dim do sizes[i] = shape(i): int(64);
        return sizes;
    }

    // BridgeLinear: out = input @ weight.T + bias
    // weight shape: [out_features, in_features], bias shape: [out_features]

    // Factory helpers for layer parameter init, kept at module scope so init
    // bodies can set fields in declaration order, as Chapel initializers require.

    proc _linearWeight(outFeatures: int, inFeatures: int): owned BridgeTensor {
        var sizes: [0..#2] uint(32) = [outFeatures: uint(32), inFeatures: uint(32)];
        return new BridgeTensor(bridgeKaimingUniform(c_ptrTo(sizes), 2: uint(32), inFeatures: int(64), true));
    }

    proc _linearBias(outFeatures: int, inFeatures: int, hasBias: bool): owned BridgeTensor {
        if !hasBias {
            var nilBT: bridge_tensor_t;
            nilBT.impl = nil;
            nilBT.was_freed = false;
            return new BridgeTensor(nilBT);
        }
        var sizes: [0..#1] uint(32) = [outFeatures: uint(32)];
        const bound = 1.0 / sqrt(inFeatures: real(64));
        return new BridgeTensor(bridgeUniform(c_ptrTo(sizes), 1: uint(32), -bound, bound, true));
    }

    proc _onesParam(dim: int): owned BridgeTensor {
        var sizes: [0..#1] uint(32) = [dim: uint(32)];
        return new BridgeTensor(bridgeOnes(c_ptrTo(sizes), 1: uint(32), true));
    }

    proc _zerosParam(dim: int): owned BridgeTensor {
        var sizes: [0..#1] uint(32) = [dim: uint(32)];
        return new BridgeTensor(bridgeZeros(c_ptrTo(sizes), 1: uint(32), true));
    }

    proc _randnParam(rows: int, cols: int): owned BridgeTensor {
        var sizes: [0..#2] uint(32) = [rows: uint(32), cols: uint(32)];
        return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), true));
    }

    // Operator fusion switch for conv nets and transformers. Off by default
    // (unfused ATen ops). In transformers it runs linear -> ReLU as one GEMM plus
    // one bias+ReLU kernel, and each pre-LN residual add + LayerNorm as one op.
    config const FuseOps = false;

    proc nilHandle(): bridge_tensor_t {
        var h: bridge_tensor_t;
        h.impl = nil;
        h.was_freed = false;
        return h;
    }

    class BridgeLinear {
        var inFeatures: int;
        var outFeatures: int;
        var hasBias: bool;
        var weight: owned BridgeTensor;
        var bias: owned BridgeTensor;  // dummy if hasBias=false; impl=nil

        proc init(inFeatures: int, outFeatures: int, hasBias: bool = true) {
            this.inFeatures = inFeatures;
            this.outFeatures = outFeatures;
            this.hasBias = hasBias;
            this.weight = _linearWeight(outFeatures, inFeatures);
            this.bias = _linearBias(outFeatures, inFeatures, hasBias);
        }

        proc forward(const ref input: borrowed BridgeTensor): owned BridgeTensor {
            return new BridgeTensor(bridgeLinear(input.handle, weight.handle, bias.handle));
        }

        // x W^T only; the bias is applied by the consumer (forwardAdd).
        proc forwardNoBias(const ref input: borrowed BridgeTensor): owned BridgeTensor {
            return new BridgeTensor(bridgeLinear(input.handle, weight.handle, nilHandle()));
        }

        // linear -> ReLU. Fused: a bias-free GEMM followed by one bias+ReLU
        // kernel whose backward also produces the bias gradient.
        proc forwardRelu(const ref x: borrowed BridgeTensor): owned BridgeTensor {
            if FuseOps && hasBias then
                return new BridgeTensor(bridgeLinearRelu(x.handle, weight.handle, bias.handle));
            var f = forward(x);
            return new BridgeTensor(Bridge.relu(f.handle));
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            into.pushBack(weight.handle);
            if hasBias then into.pushBack(bias.handle);
        }
    }

    // BridgeLayerNorm: normalizes over the last `normalizedShape` dim(s).
    // weight + bias are learnable, shape = normalizedShape.

    class BridgeLayerNorm {
        var dModel: int;
        var eps: real(64);
        var weight: owned BridgeTensor;
        var bias: owned BridgeTensor;
        var normShape: [0..#1] uint(32);

        proc init(dModel: int, eps: real(64) = 1e-5) {
            this.dModel = dModel;
            this.eps = eps;
            this.weight = _onesParam(dModel);
            this.bias = _zerosParam(dModel);
            this.normShape = [dModel: uint(32)];
        }

        proc forward(const ref input: borrowed BridgeTensor): owned BridgeTensor {
            return new BridgeTensor(bridgeLayerNorm(
                input.handle,
                c_ptrTo(this.normShape), 1: uint(32),
                weight.handle, bias.handle, eps));
        }

        // Pre-LN residual step: s = x + (d [+ dBias]); returns LN(s) and stores
        // the updated residual stream s in sOut (caller wraps it). One fused op
        // under FuseOps (bridge_add_layer_norm), else add + LayerNorm.
        proc forwardAdd(const ref x: borrowed BridgeTensor, const ref d: borrowed BridgeTensor,
                        dBias: bridge_tensor_t, ref sOut: bridge_tensor_t): owned BridgeTensor {
            return new BridgeTensor(bridgeAddLayerNorm(x.handle, d.handle, dBias,
                                                       weight.handle, bias.handle, eps, c_ptrTo(sOut)));
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            into.pushBack(weight.handle);
            into.pushBack(bias.handle);
        }
    }

    // BridgeEmbedding: token / position embedding lookup table.
    // weight shape: [vocabSize, dModel]; indices (int64) shape: [...]; output: [..., dModel].

    class BridgeEmbedding {
        var vocabSize: int;
        var dModel: int;
        var paddingIdx: int(64);
        var weight: owned BridgeTensor;

        proc init(vocabSize: int, dModel: int, paddingIdx: int(64) = -1) {
            this.vocabSize = vocabSize;
            this.dModel = dModel;
            this.paddingIdx = paddingIdx;
            this.weight = _randnParam(vocabSize, dModel);
        }

        // indices must be an int64 BridgeTensor (built via bridgeFromBlobInt64).
        proc forward(const ref indices: borrowed BridgeTensor): owned BridgeTensor {
            return new BridgeTensor(bridgeEmbedding(weight.handle, indices.handle, paddingIdx));
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            into.pushBack(weight.handle);
        }
    }

    // BridgeDropout: applies dropout during training.

    class BridgeDropout {
        var p: real(64);
        var training: bool;

        proc init(p: real(64) = 0.1, training: bool = true) {
            this.p = p;
            this.training = training;
        }

        proc forward(const ref input: borrowed BridgeTensor): owned BridgeTensor {
            return new BridgeTensor(Bridge.dropout(input.handle, p, training));
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            // no parameters
        }
    }

    // BridgeMultiHeadAttention
    //
    // Inputs: query [B, Lq, dModel], key [B, Lk, dModel], value [B, Lk, dModel]
    // Output:        [B, Lq, dModel]
    //
    // Holds Q/K/V/output projections. Internally splits the projection output
    // into nHead heads of dimension dHead = dModel/nHead, then runs
    // scaled_dot_product_attention.

    class BridgeMultiHeadAttention {
        var dModel: int;
        var nHead: int;
        var dHead: int;
        var qProj: owned BridgeLinear;
        var kProj: owned BridgeLinear;
        var vProj: owned BridgeLinear;
        var outProj: owned BridgeLinear;
        var dropoutP: real(64);
        var isCausal: bool;

        proc init(dModel: int, nHead: int, dropoutP: real(64) = 0.0, isCausal: bool = false) {
            if dModel % nHead != 0 then
                halt("dModel must be divisible by nHead");
            this.dModel = dModel;
            this.nHead = nHead;
            this.dHead = dModel / nHead;
            this.qProj = new BridgeLinear(dModel, dModel);
            this.kProj = new BridgeLinear(dModel, dModel);
            this.vProj = new BridgeLinear(dModel, dModel);
            this.outProj = new BridgeLinear(dModel, dModel);
            this.dropoutP = dropoutP;
            this.isCausal = isCausal;
        }

        // Reshape [B, L, dModel] -> [B, nHead, L, dHead] (so SDPA sees correct shape).
        proc splitHeads(const ref t: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            // [B, L, dModel] -> [B, L, nHead, dHead]
            var newShape4 = shapeToInt64((B, L, nHead, dHead));
            var reshaped = new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(newShape4), 4: uint(32)));
            // [B, L, nHead, dHead] -> [B, nHead, L, dHead]
            return new BridgeTensor(bridgeTranspose(reshaped.handle, 1, 2));
        }

        // Reshape [B, nHead, L, dHead] -> [B, L, dModel]
        proc combineHeads(const ref t: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            // transpose [B, nHead, L, dHead] -> [B, L, nHead, dHead]
            var transposed = new BridgeTensor(bridgeTranspose(t.handle, 1, 2));
            // must be contiguous before reshape across permuted axes
            var contig = new BridgeTensor(bridgeContiguous(transposed.handle));
            var newShape3 = shapeToInt64((B, L, dModel));
            return new BridgeTensor(bridgeReshape(contig.handle, c_ptrTo(newShape3), 3: uint(32)));
        }

        // Q, K, V each shape [B, L, dModel].
        proc forward(const ref q: borrowed BridgeTensor,
                     const ref k: borrowed BridgeTensor,
                     const ref v: borrowed BridgeTensor,
                     B: int, Lq: int, Lk: int, outBias: bool = true): owned BridgeTensor {
            // Project
            var Q = qProj.forward(q);
            var K = kProj.forward(k);
            var V = vProj.forward(v);
            return attend(Q.borrow(), K.borrow(), V.borrow(), B, Lq, Lk, outBias);
        }

        // Attention on projected Q [B, Lq, d], K, V [B, Lk, d], then the output projection.
        proc attend(const ref Q: borrowed BridgeTensor, const ref K: borrowed BridgeTensor,
                    const ref V: borrowed BridgeTensor, B: int, Lq: int, Lk: int,
                    outBias: bool = true): owned BridgeTensor {
            // Split into heads: [B, nHead, L, dHead]
            var Qh = splitHeads(Q.borrow(), B, Lq);
            var Kh = splitHeads(K.borrow(), B, Lk);
            var Vh = splitHeads(V.borrow(), B, Lk);

            // SDPA
            var nilMask: bridge_tensor_t;
            nilMask.impl = nil;
            nilMask.was_freed = false;
            var attn = new BridgeTensor(bridgeScaledDotProductAttention(
                Qh.handle, Kh.handle, Vh.handle, nilMask, dropoutP, isCausal));

            // Combine heads back
            var combined = combineHeads(attn.borrow(), B, Lq);

            // Output projection (outBias=false: x W_o^T only, the caller adds b_o)
            if !outBias then return outProj.forwardNoBias(combined.borrow());
            return outProj.forward(combined.borrow());
        }

        // Self-attention shortcut: forward(x) <=> forward(x, x, x).
        // Fused (FuseOps): the three projections of the same x run as one op
        // (bias inside each GEMM; one input gradient accumulated by the GEMMs).
        proc forward(const ref x: borrowed BridgeTensor, B: int, L: int, outBias: bool = true): owned BridgeTensor {
            if FuseOps && qProj.hasBias && kProj.hasBias && vProj.hasBias {
                var qh = nilHandle(), kh = nilHandle(), vh = nilHandle();
                bridgeQkvProj(x.handle, qProj.weight.handle, kProj.weight.handle, vProj.weight.handle,
                              qProj.bias.handle, kProj.bias.handle, vProj.bias.handle,
                              c_ptrTo(qh), c_ptrTo(kh), c_ptrTo(vh));
                var Q = new BridgeTensor(qh), K = new BridgeTensor(kh), V = new BridgeTensor(vh);
                return attend(Q.borrow(), K.borrow(), V.borrow(), B, L, L, outBias);
            }
            return forward(x, x, x, B, L, L, outBias);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            qProj.collectParams(into);
            kProj.collectParams(into);
            vProj.collectParams(into);
            outProj.collectParams(into);
        }
    }

    // BridgeTransformerEncoderLayer
    //
    // Pre-LN variant (more stable to train). Layer norm before attention/FFN.
    //   x = x + dropout(self_attn(norm1(x)))
    //   x = x + dropout(linear2(activation(linear1(norm2(x)))))

    class BridgeTransformerEncoderLayer {
        var dModel: int;
        var nHead: int;
        var dimFf: int;
        var dropoutP: real(64);
        var selfAttn: owned BridgeMultiHeadAttention;
        var linear1: owned BridgeLinear;
        var linear2: owned BridgeLinear;
        var norm1: owned BridgeLayerNorm;
        var norm2: owned BridgeLayerNorm;
        var dropout: owned BridgeDropout;
        var training: bool;

        proc init(dModel: int, nHead: int, dimFf: int = 2048,
                  dropoutP: real(64) = 0.1, training: bool = true) {
            this.dModel = dModel;
            this.nHead = nHead;
            this.dimFf = dimFf;
            this.dropoutP = dropoutP;
            this.selfAttn = new BridgeMultiHeadAttention(dModel, nHead, dropoutP);
            this.linear1 = new BridgeLinear(dModel, dimFf);
            this.linear2 = new BridgeLinear(dimFf, dModel);
            this.norm1 = new BridgeLayerNorm(dModel);
            this.norm2 = new BridgeLayerNorm(dModel);
            this.dropout = new BridgeDropout(dropoutP, training);
            this.training = training;
        }

        // x shape: [B, L, dModel]
        proc forward(const ref x: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            // Pre-LN self-attention block: x = x + dropout(self_attn(norm1(x)))
            var x_norm1 = norm1.forward(x);
            var attn_out = selfAttn.forward(x_norm1.borrow(), B, L);
            var attn_drop = dropout.forward(attn_out.borrow());
            // residual: x + attn_drop. Build via elementwise add (preserves grad).
            var after_attn = new BridgeTensor(Bridge.addTwoArrays(x.handle, attn_drop.handle));

            // Pre-LN FFN block: x = x + dropout(linear2(relu(linear1(norm2(x)))))
            var x_norm2 = norm2.forward(after_attn.borrow());
            var hidden = linear1.forward(x_norm2.borrow());
            var hidden_act = new BridgeTensor(Bridge.relu(hidden.handle));
            var ffn_out = linear2.forward(hidden_act.borrow());
            var ffn_drop = dropout.forward(ffn_out.borrow());
            var output = new BridgeTensor(Bridge.addTwoArrays(after_attn.handle, ffn_drop.handle));
            return output;
        }

        // Fused pre-LN path: usable when no dropout is active between the
        // sublayer outputs and the residual adds.
        proc fusable(): bool do return FuseOps && (dropoutP == 0.0 || !dropout.training);

        // Same math as forward, with each residual add fused into the LayerNorm
        // that follows it. Input: residual stream s and y = norm1(s) (computed
        // by the previous layer's fused op). Returns nextNorm(s_out) and stores
        // the updated residual stream s_out in sOut. The out-projection and linear2
        // biases are added inside the fused ops.
        proc forwardFused(const ref s: borrowed BridgeTensor, const ref y: borrowed BridgeTensor,
                          nextNorm: borrowed BridgeLayerNorm, B: int, L: int,
                          ref sOut: bridge_tensor_t): owned BridgeTensor {
            var attn = selfAttn.forward(y, B, L, outBias=false);
            var s1h = nilHandle();
            var y2 = norm2.forwardAdd(s, attn.borrow(), selfAttn.outProj.bias.handle, s1h);
            var s1 = new BridgeTensor(s1h);
            var hidden = linear1.forwardRelu(y2.borrow());
            var f = linear2.forwardNoBias(hidden.borrow());
            return nextNorm.forwardAdd(s1.borrow(), f.borrow(), linear2.bias.handle, sOut);
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            selfAttn.collectParams(into);
            linear1.collectParams(into);
            linear2.collectParams(into);
            norm1.collectParams(into);
            norm2.collectParams(into);
            // dropout has no params
        }
    }

    // BridgeTransformerEncoder: stack of N encoder layers + final norm.

    class BridgeTransformerEncoder {
        var numLayers: int;
        var dModel: int;
        var layers: list(owned BridgeTransformerEncoderLayer?);
        var finalNorm: owned BridgeLayerNorm;

        proc init(dModel: int, nHead: int, numLayers: int,
                  dimFf: int = 2048, dropoutP: real(64) = 0.1, training: bool = true) {
            this.numLayers = numLayers;
            this.dModel = dModel;
            this.layers = new list(owned BridgeTransformerEncoderLayer?);
            this.finalNorm = new BridgeLayerNorm(dModel);
            init this;
            for i in 0..#numLayers do
                this.layers.pushBack(
                    new BridgeTransformerEncoderLayer(dModel, nHead, dimFf, dropoutP, training));
        }

        proc nextNorm(i: int): borrowed BridgeLayerNorm {
            if i + 1 < numLayers then return layers[i + 1]!.norm1.borrow();
            return finalNorm.borrow();
        }

        proc forward(const ref x: borrowed BridgeTensor, B: int, L: int): owned BridgeTensor {
            if layers[0]!.fusable() {
                // Fused: layer i's last residual add runs with layer i+1's norm1
                // (or finalNorm) as one op; only the first norm1 stands alone.
                var y = layers[0]!.norm1.forward(x);
                var sh = nilHandle();
                y = layers[0]!.forwardFused(x, y.borrow(), nextNorm(0), B, L, sh);
                var s = new BridgeTensor(sh);
                for i in 1..<numLayers {
                    var sh2 = nilHandle();
                    y = layers[i]!.forwardFused(s.borrow(), y.borrow(), nextNorm(i), B, L, sh2);
                    s = new BridgeTensor(sh2);
                }
                return y;
            }
            // First layer applied to the input, then layers 1..numLayers-1
            // applied to the previous layer's output.
            var current = layers[0]!.forward(x, B, L);
            for i in 1..<numLayers do
                current = layers[i]!.forward(current.borrow(), B, L);
            return finalNorm.forward(current.borrow());
        }

        proc collectParams(ref into: list(bridge_tensor_t)) {
            for i in 0..#numLayers do
                layers[i]!.collectParams(into);
            finalNorm.collectParams(into);
        }
    }

    // Helper: gather all params from a module that exposes collectParams,
    // and return as a Chapel array suitable for Adam/SGD construction.

    proc collectParamsArray(const ref m): [] bridge_tensor_t {
        var lst = new list(bridge_tensor_t);
        m.collectParams(lst);
        var arr: [0..#lst.size] bridge_tensor_t;
        for i in 0..#lst.size do arr[i] = lst[i];
        return arr;
    }
}
