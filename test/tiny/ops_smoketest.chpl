// ops smoke test: exercise extra Bridge ops needed for
// CNN / RNN / LM models. Validates shape + (approximate) values for:
// sigmoid, tanh, avg_pool2d, adaptive_avg_pool2d, cat, stack, tensor_cast,
// and the NULL-bias conv2d guard.
// CPU-only (default device); no GPU required.

use Bridge;
use BridgeLayers;
use CTypes;
use Math;

proc btFromData(const ref data: [] real(32), shape: ?dim*int, requiresGrad: bool = false): owned BridgeTensor {
    var sizes: [0..<dim] uint(32);
    for i in 0..<dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(Bridge.bridgeFromBlobCopy(
        c_ptrToConst(data): c_ptr(real(32)),
        c_ptrTo(sizes),
        dim: uint(32),
        requiresGrad));
}

proc approxEq(a: real(32), b: real(32), tol: real(32) = 1e-3): bool do
    return abs(a - b) <= tol;

proc main() {
    writeln("ops smoke test");
    var pass = true;

    // sigmoid
    {
        var d = [-2.0, -1.0, 0.0, 1.0, 2.0]: real(32);
        var x = btFromData(d, (5,));
        var y = new BridgeTensor(bridgeSigmoid(x.handle));
        const a = y.toArray(1);
        const ok = approxEq(a[2], 0.5) && approxEq(a[4], 0.880797) && approxEq(a[0], 0.119203);
        writeln("sigmoid: [", a[0], ", ..., ", a[4], "]  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // tanh
    {
        var d = [-2.0, -1.0, 0.0, 1.0, 2.0]: real(32);
        var x = btFromData(d, (5,));
        var y = new BridgeTensor(bridgeTanh(x.handle));
        const a = y.toArray(1);
        const ok = approxEq(a[2], 0.0) && approxEq(a[3], 0.761594) && approxEq(a[0], -0.964028);
        writeln("tanh: [", a[0], ", ..., ", a[4], "]  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // avg_pool2d [1,1,4,4], k=2 s=2
    {
        var d: [0..#16] real(32);
        for i in 0..#16 do d[i] = (i + 1): real(32);
        var x = btFromData(d, (1, 1, 4, 4));
        var y = new BridgeTensor(bridgeAvgPool2d(x.handle, 2, 2, 0, false, true));
        const a = y.toArray(4);
        // top-left 2x2 block avg = (1+2+5+6)/4 = 3.5
        const ok = approxEq(a[0, 0, 0, 0], 3.5) && approxEq(a[0, 0, 1, 1], 13.5);
        writeln("avg_pool2d: out[0,0,0,0]=", a[0,0,0,0], " out[0,0,1,1]=", a[0,0,1,1], "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // adaptive_avg_pool2d [1,1,4,4] -> (1,1) = global mean = 8.5
    {
        var d: [0..#16] real(32);
        for i in 0..#16 do d[i] = (i + 1): real(32);
        var x = btFromData(d, (1, 1, 4, 4));
        var y = new BridgeTensor(bridgeAdaptiveAvgPool2d(x.handle, 1, 1));
        const a = y.toArray(4);
        const ok = approxEq(a[0, 0, 0, 0], 8.5);
        writeln("adaptive_avg_pool2d global mean=", a[0,0,0,0], "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // cat along dim 0
    {
        var d1 = [1.0, 2.0, 3.0, 4.0]: real(32);
        var d2 = [5.0, 6.0, 7.0, 8.0]: real(32);
        var a1 = btFromData(d1, (2, 2));
        var a2 = btFromData(d2, (2, 2));
        var handles: [0..#2] bridge_tensor_t = [a1.handle, a2.handle];
        var y = new BridgeTensor(bridgeCat(c_ptrTo(handles), 2: uint(32), 0));
        const shp = y.getShape(2);
        const a = y.toArray(2);
        const ok = (shp(0) == 4 && shp(1) == 2) && approxEq(a[3, 1], 8.0);
        writeln("cat dim0 shape=", shp, " last=", a[3,1], "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // stack along dim 0
    {
        var d1 = [1.0, 2.0, 3.0, 4.0]: real(32);
        var d2 = [5.0, 6.0, 7.0, 8.0]: real(32);
        var a1 = btFromData(d1, (2, 2));
        var a2 = btFromData(d2, (2, 2));
        var handles: [0..#2] bridge_tensor_t = [a1.handle, a2.handle];
        var y = new BridgeTensor(bridgeStack(c_ptrTo(handles), 2: uint(32), 0));
        const shp = y.getShape(3);
        const ok = (shp(0) == 2 && shp(1) == 2 && shp(2) == 2);
        writeln("stack dim0 shape=", shp, "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // tensor_cast fp32 -> bf16 -> fp32 (CPU); values approx preserved
    {
        var d = [1.5, -2.25, 3.125, 100.0]: real(32);
        var x = btFromData(d, (4,));
        var bf = new BridgeTensor(bridgeTensorCast(x.handle, 2)); // 2 = bf16
        var back = new BridgeTensor(bridgeTensorCast(bf.handle, 0)); // 0 = fp32
        const a = back.toArray(1);
        // bf16 has ~3 significant digits; tolerate coarse rounding
        const ok = approxEq(a[0], 1.5, 0.05) && approxEq(a[3], 100.0, 1.0);
        writeln("tensor_cast bf16 round-trip: ", a[0], ", ", a[3], "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    // conv2d with NULL bias
    {
        var inp: [0..#9] real(32);
        for i in 0..#9 do inp[i] = (i + 1): real(32); // [1,1,3,3] = 1..9
        var ker = [1.0, 0.0, 0.0, 1.0]: real(32); // [1,1,2,2]
        var x = btFromData(inp, (1, 1, 3, 3));
        var w = btFromData(ker, (1, 1, 2, 2));
        var nilBias: bridge_tensor_t;
        nilBias.impl = nil;
        nilBias.was_freed = false;
        var y = new BridgeTensor(conv2d(x.handle, w.handle, nilBias, 1, 0));
        const shp = y.getShape(4);
        const a = y.toArray(4);
        // out[0,0,0,0] = in[0,0]*1 + in[1,1]*1 = 1 + 5 = 6
        const ok = (shp(2) == 2 && shp(3) == 2) && approxEq(a[0, 0, 0, 0], 6.0);
        writeln("conv2d NULL-bias shape=", shp, " out[0,0,0,0]=", a[0,0,0,0], "  ", if ok then "OK" else "FAIL");
        pass &&= ok;
    }

    writeln("ops smoke test ", if pass then "PASSED" else "FAILED", "");
    if !pass then exit(1);
}
