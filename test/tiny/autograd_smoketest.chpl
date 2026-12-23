// autograd smoke test.
//
// Transformer primitives directly via Bridge: layer_norm, transpose,
// reshape, slice, sum_dim, mean_dim, mul, exp, linear, SDPA.
// Autograd + Adam + MSE loss. Trains a single-scalar parameter to
// learn y = 2 * x.

use Tensor;
use CTypes;
import Bridge;

config const NumEpochs = 200;

// Helper to construct a BridgeTensor from a Chapel real(32) array with given shape.
// shape is a tuple of int.
proc btFromData(const ref data: [] real(32), shape: ?dim*int, requiresGrad: bool = false): owned Bridge.BridgeTensor {
    var sizes: [0..<dim] uint(32);
    for i in 0..<dim do sizes[i] = shape(i): uint(32);
    return new Bridge.BridgeTensor(Bridge.bridgeFromBlob(
        c_ptrToConst(data): c_ptr(real(32)),
        c_ptrTo(sizes),
        dim: uint(32),
        requiresGrad));
}

proc main() {
    writeln("autograd smoke test");

    type f = real(32);

    // shape ops, reductions, elementwise
    writeln("shape and reduction ops");

    // 2x3 input
    var data2x3: [0..#6] f = [1.0:f, 2.0:f, 3.0:f, 4.0:f, 5.0:f, 6.0:f];
    var x = btFromData(data2x3, (2, 3));
    writeln("x materialized: ", x.toArray(2));

    // transpose -> 3x2
    var xt = new Bridge.BridgeTensor(Bridge.bridgeTranspose(x.handle, 0, 1));
    writeln("x.T (3x2): ", xt.toArray(2));

    // reshape to 1x6
    var newshape: [0..#2] int(64) = [1, 6];
    var xFlat = new Bridge.BridgeTensor(Bridge.bridgeReshape(x.handle, c_ptrTo(newshape), 2: uint(32)));
    writeln("x reshaped to 1x6: ", xFlat.toArray(2));

    // sum across dim 1 (rows of x) -> shape [2]
    var xSum = new Bridge.BridgeTensor(Bridge.bridgeSumDim(x.handle, 1, false));
    writeln("x.sum(dim=1): ", xSum.toArray(1));

    // mean across dim 0 -> shape [3]
    var xMean = new Bridge.BridgeTensor(Bridge.bridgeMeanDim(x.handle, 0, false));
    writeln("x.mean(dim=0): ", xMean.toArray(1));

    // elementwise mul scalar
    var xScaled = new Bridge.BridgeTensor(Bridge.bridgeMulScalar(x.handle, 10.0));
    writeln("x * 10: ", xScaled.toArray(2));

    // exp of small vector
    var dataSmall: [0..#3] f = [0.0:f, 1.0:f, 2.0:f];
    var s = btFromData(dataSmall, (3,));
    var sExp = new Bridge.BridgeTensor(Bridge.bridgeExp(s.handle));
    writeln("exp([0,1,2]): ", sExp.toArray(1));

    // layer_norm
    writeln("layer_norm");
    var lnNormShape: [0..#1] uint(32) = [3: uint(32)];
    var nilBT: Bridge.bridge_tensor_t;
    nilBT.impl = nil;
    nilBT.was_freed = false;
    var xLn = new Bridge.BridgeTensor(Bridge.bridgeLayerNorm(
        x.handle, c_ptrTo(lnNormShape), 1: uint(32),
        nilBT, nilBT, 1e-5));
    writeln("layer_norm(x, dim=-1, no weight/bias): ", xLn.toArray(2));

    // linear
    writeln("linear (Bridge.linear)");
    // y = x @ W^T + b. x [2,3], W [4,3], b [4] -> y [2,4]
    var wData: [0..#12] f = [1.0:f, 0.0:f, 0.0:f,
                             0.0:f, 1.0:f, 0.0:f,
                             0.0:f, 0.0:f, 1.0:f,
                             1.0:f, 1.0:f, 1.0:f];
    var W = btFromData(wData, (4, 3));
    var bData: [0..#4] f = [0.0:f, 0.0:f, 0.0:f, 100.0:f];
    var b = btFromData(bData, (4,));
    var y = new Bridge.BridgeTensor(Bridge.bridgeLinear(x.handle, W.handle, b.handle));
    writeln("linear(x, W, b) (2x4): ", y.toArray(2));

    // scaled_dot_product_attention
    writeln("scaled_dot_product_attention");
    var qData: [0..#8] f = [1.0:f, 0.0:f, 0.0:f, 0.0:f,
                            0.0:f, 1.0:f, 0.0:f, 0.0:f];
    var kData: [0..#8] f = [1.0:f, 0.0:f, 0.0:f, 0.0:f,
                            0.0:f, 1.0:f, 0.0:f, 0.0:f];
    var vData: [0..#8] f = [10.0:f, 20.0:f, 30.0:f, 40.0:f,
                            100.0:f, 200.0:f, 300.0:f, 400.0:f];
    var Q = btFromData(qData, (1, 1, 2, 4));
    var K = btFromData(kData, (1, 1, 2, 4));
    var V = btFromData(vData, (1, 1, 2, 4));
    var attn = new Bridge.BridgeTensor(Bridge.bridgeScaledDotProductAttention(
        Q.handle, K.handle, V.handle, nilBT, 0.0, false));
    writeln("SDPA output (1,1,2,4): ", attn.toArray(4));

    // train y = 2x with Adam + MSE
    writeln("train y = 2x");

    var wParamData: [0..#1] f = [0.0:f];
    var wParam = btFromData(wParamData, (1,), requiresGrad=true);
    writeln("Initial w: ", wParam.toArray(1)[0]);
    writeln("Initial requires_grad: ", wParam.requiresGrad());

    var xsData: [0..#8] f;
    var ysData: [0..#8] f;
    for i in 0..#8 {
        xsData[i] = (i + 1): f;
        ysData[i] = 2.0:f * xsData[i];
    }
    var xs = btFromData(xsData, (8,));
    var ys = btFromData(ysData, (8,));

    var params: [0..#1] Bridge.bridge_tensor_t;
    params[0] = wParam.handle;
    var opt = new Bridge.Adam(params, lr=0.1);

    for epoch in 1..NumEpochs {
        opt.zeroGrad();
        // y_hat = w * xs (scalar broadcast over [8])
        var yHat = Bridge.bridgeMul(wParam.handle, xs.handle);
        // loss = MSE(y_hat, ys)
        var loss = Bridge.bridgeMseLoss(yHat, ys.handle);
        // backward
        Bridge.bridgeBackward(loss, false);
        opt.step();
        const lossVal = Bridge.bridgeItem(loss);
        if epoch == 1 || epoch % 50 == 0 || epoch == NumEpochs {
            writeln("epoch ", epoch:string, "  loss = ", lossVal, "  w = ", wParam.toArray(1)[0]);
        }
        Bridge.freeBridgeTensor(yHat);
        Bridge.freeBridgeTensor(loss);
    }

    const learnedW = wParam.toArray(1)[0];
    writeln("\nLearned w = ", learnedW, " (target = 2.0)");
    if abs(learnedW - 2.0:f) < 0.01:f then
        writeln("autograd training PASSED (|w - 2| < 0.01)");
    else
        writeln("autograd training FAILED (|w - 2| = ", abs(learnedW - 2.0:f), ")");

    writeln("autograd smoke test complete");
}
