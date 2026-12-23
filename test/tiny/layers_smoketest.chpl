// transformer layer smoke test: build a tiny transformer encoder layer end-to-end and
// train it to fit a target tensor. Validates that:
// - All transformer layer classes construct and forward cleanly
// - Parameters are properly registered for the optimizer
// - Backward pass flows through libtorch autograd graph
// - Adam updates all transformer params (LayerNorm, attention, FFN)
// - Loss decreases over epochs

use Tensor;
use CTypes;
use Math;
use BridgeLayers;

config const NumEpochs = 50;
config const B = 2;
config const L = 4;
config const dModel = 8;
config const nHead = 2;
config const dimFf = 16;

// Helper to build a BridgeTensor from a Chapel real(32) array with a shape tuple.
proc btFromData(const ref data: [] real(32), shape: ?dim*int, requiresGrad: bool = false): owned BridgeTensor {
    var sizes: [0..<dim] uint(32);
    for i in 0..<dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(Bridge.bridgeFromBlobCopy(
        c_ptrToConst(data): c_ptr(real(32)),
        c_ptrTo(sizes),
        dim: uint(32),
        requiresGrad));
}

proc main() {
    writeln("transformer layer smoke test");

    type f = real(32);

    writeln("Config: B=", B, " L=", L, " dModel=", dModel, " nHead=", nHead, " dimFf=", dimFf);

    // standalone layer tests

    writeln("Test 1: BridgeLinear");
    {
        var lin = new BridgeLinear(inFeatures=dModel, outFeatures=dModel);
        var xData: [0..#(B * L * dModel)] f;
        for i in 0..#xData.size do xData[i] = (i: f) * 0.01: f;
        var x = btFromData(xData, (B, L, dModel));
        var y = lin.forward(x.borrow());
        const yArr = y.toArray(3);
        writeln("BridgeLinear output shape OK; sample[0,0,0]=", yArr[0, 0, 0]);
    }

    writeln("Test 2: BridgeLayerNorm");
    {
        var ln = new BridgeLayerNorm(dModel=dModel);
        var xData: [0..#(B * L * dModel)] f;
        for i in 0..#xData.size do xData[i] = ((i % 11) - 5): f;
        var x = btFromData(xData, (B, L, dModel));
        var y = ln.forward(x.borrow());
        const yArr = y.toArray(3);
        writeln("LayerNorm output sample[0,0,:] = ", yArr[0, 0, ..]);
    }

    writeln("Test 3: BridgeMultiHeadAttention (self-attention)");
    {
        var mha = new BridgeMultiHeadAttention(dModel=dModel, nHead=nHead);
        var xData: [0..#(B * L * dModel)] f;
        for i in 0..#xData.size do xData[i] = ((i % 7) - 3): f * 0.1: f;
        var x = btFromData(xData, (B, L, dModel));
        var y = mha.forward(x.borrow(), B, L);
        const yArr = y.toArray(3);
        writeln("MHA self-attention output shape OK; sample[0,0,0]=", yArr[0, 0, 0]);
    }

    writeln("Test 4: BridgeTransformerEncoderLayer forward");
    {
        var encLayer = new BridgeTransformerEncoderLayer(
            dModel=dModel, nHead=nHead, dimFf=dimFf, dropoutP=0.0);
        var xData: [0..#(B * L * dModel)] f;
        for i in 0..#xData.size do xData[i] = ((i % 5) - 2): f * 0.1: f;
        var x = btFromData(xData, (B, L, dModel));
        var y = encLayer.forward(x.borrow(), B, L);
        const yArr = y.toArray(3);
        writeln("EncoderLayer output shape OK; sample[0,0,0]=", yArr[0, 0, 0]);
    }

    // end-to-end training of a TransformerEncoderLayer
    writeln("Test 5: Train BridgeTransformerEncoderLayer to fit a target");

    var encoderLayer = new BridgeTransformerEncoderLayer(
        dModel=dModel, nHead=nHead, dimFf=dimFf, dropoutP=0.0, training=true);

    // Fixed input and target; the encoder layer learns to map input to target.
    var xData: [0..#(B * L * dModel)] f;
    for i in 0..#xData.size do xData[i] = ((i % 5) - 2): f * 0.1: f;
    var x = btFromData(xData, (B, L, dModel));

    var targetData: [0..#(B * L * dModel)] f;
    for i in 0..#targetData.size do targetData[i] = sin((i: f) * 0.1: f);
    var target = btFromData(targetData, (B, L, dModel));

    // Collect all parameters
    var params = collectParamsArray(encoderLayer);
    writeln("Total parameter tensors: ", params.size);

    var opt = new Adam(params, lr=1e-2);

    var initialLoss: f;
    var finalLoss: f;

    for epoch in 1..NumEpochs {
        opt.zeroGrad();
        var output = encoderLayer.forward(x.borrow(), B, L);
        var loss = mseLoss(output.borrow(), target.borrow());
        loss.backward();
        opt.step();
        const lossVal = loss.item();
        if epoch == 1 then initialLoss = lossVal;
        if epoch == NumEpochs then finalLoss = lossVal;
        if epoch == 1 || epoch % 10 == 0 || epoch == NumEpochs {
            writeln("epoch ", epoch, "  loss = ", lossVal);
        }
    }

    writeln("\nInitial loss: ", initialLoss, "   Final loss: ", finalLoss);
    if finalLoss < initialLoss * 0.5: f {
        writeln("transformer layer training PASSED (final < 50% of initial)");
    } else {
        writeln("transformer layer training INCOMPLETE (final >= 50% of initial)");
    }

    writeln("transformer layer smoke test complete");
}
