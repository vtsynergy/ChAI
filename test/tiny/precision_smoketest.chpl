// precision smoke test for the mixed-precision bridge ops:
//   - an autocast region (bf16) around a matmul produces finite output
//   - CUDA peak-memory stats are reported
//   - bridge_scaled_mm (FP8) needs Hopper: it returns impl=NULL on A100 and a
//     finite result on H200
// GPU-only. Run on A100 (scaled_mm expected NULL) and H200 (scaled_mm result).

use Bridge;
use BridgeLayers;
use CTypes;
use Math;

config const N = 256;

proc randn2(r: int, c: int): owned BridgeTensor {
    var sizes: [0..#2] uint(32) = [r: uint(32), c: uint(32)];
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), false));
}
proc ones1(): owned BridgeTensor {
    var sizes: [0..#1] uint(32) = [1: uint(32)];
    return new BridgeTensor(bridgeOnes(c_ptrTo(sizes), 1: uint(32), false));
}

proc main() {
    writeln("precision smoke test");
    Bridge.useGPU();
    var pass = true;

    // Allocate first so the CUDA caching allocator is initialized before its
    // peak-stat API is used (resetPeakStats on an untouched device throws).
    var a = randn2(N, N);
    var b = randn2(N, N);
    Bridge.cudaSync();
    bridgeCudaResetPeakMem();

    // fp32 matmul
    var c0 = new BridgeTensor(matmul(a.handle, b.handle));
    var s0 = new BridgeTensor(bridgeSumAll(c0.handle));
    Bridge.cudaSync();
    const sum0 = s0.item();

    // bf16 autocast matmul
    bridgeAutocastBegin(1, 2); // device=CUDA, dtype=bf16
    var c1 = new BridgeTensor(matmul(a.handle, b.handle));
    bridgeAutocastEnd(1);
    var s1 = new BridgeTensor(bridgeSumAll(c1.handle));
    Bridge.cudaSync();
    const sum1 = s1.item();

    const acOk = !isNan(sum1) && !isInf(sum1);
    // Only finiteness is checked; the bf16 sum is printed next to the fp32 sum.
    writeln("matmul fp32 sum=", sum0, "  bf16-autocast sum=", sum1, "  ", if acOk then "OK" else "FAIL");
    pass &&= acOk;

    const peak = bridgeCudaMaxMemAllocated();
    const memOk = peak > 0;
    writeln("CUDA peak mem allocated = ", peak, " bytes  ", if memOk then "OK" else "FAIL");
    pass &&= memOk;

    // FP8 scaled_mm: cast inputs to fp8, tensorwise scales = 1.0.
    // cuBLASLt FP8 requires a row-major [M,K] and b COLUMN-major [K,N]; a
    // transpose of a row-major tensor is column-major, so pass bf8.t().
    var af8 = new BridgeTensor(bridgeTensorCast(a.handle, 3)); // 3 = float8_e4m3fn
    var bf8 = new BridgeTensor(bridgeTensorCast(b.handle, 3));
    var bf8t = new BridgeTensor(bridgeTranspose(bf8.handle, 0, 1)); // column-major
    var sa = ones1();
    var sb = ones1();
    var r = bridgeScaledMm(af8.handle, bf8t.handle, sa.handle, sb.handle, 2); // out bf16
    if r.impl == nil {
        writeln("scaled_mm returned NULL (expected on sm_80/A100; FP8 needs Hopper) - OK");
    } else {
        var rt = new BridgeTensor(r);
        var sr = new BridgeTensor(bridgeSumAll(rt.handle));
        Bridge.cudaSync();
        const sumr = sr.item();
        const fp8Ok = !isNan(sumr) && !isInf(sumr);
        writeln("scaled_mm (FP8) produced result, sum=", sumr, "  ", if fp8Ok then "OK (Hopper)" else "FAIL");
        pass &&= fp8Ok;
    }

    writeln("\nprecision smoke test ", if pass then "PASSED" else "FAILED", "");
    if !pass then exit(1);
}
