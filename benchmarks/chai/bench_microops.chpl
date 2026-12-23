// ChAI microbenchmarks, per-op latencies on identical shapes to the
// PyTorch counterpart at benchmarks/pytorch/bench_microops.py.
//
// All ops route through Bridge -> libtorch with persistent at::Tensor handles.

use Tensor;
use BridgeLayers;
use CTypes;
use Time;
use Math;
use Sort;
use IO;

config const WarmupIters = 10;
config const TimedIters = 200;
config const Device: string = "cpu"; // "cpu" | "gpu" device toggle

proc randn(shape: ?dim*int): owned BridgeTensor {
    var sizes: [0..#dim] uint(32);
    for i in 0..#dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
}

// Record one timing into the array.
inline proc startSw(): stopwatch {
    var sw = new stopwatch();
    sw.start();
    return sw;
}

proc fmtUs(t: real(64)): string {
    return try! "%.2dr".format(t);
}

proc reportTimes(name: string, ref times: [] real(64)) {
    sort(times);
    const meanT = (+ reduce times) / times.size;
    var sumSq: real(64) = 0;
    for t in times do sumSq += (t - meanT) ** 2;
    const stdT = sqrt(sumSq / times.size);
    const p50T = times[times.size / 2];
    const p95T = times[(times.size * 95) / 100];
    writeln(name, " mean=", fmtUs(meanT),
            " us  std=", fmtUs(stdT),
            " us  p50=", fmtUs(p50T),
            " us  p95=", fmtUs(p95T), " us");
}

proc main() {
    writeln("ChAI microbenchmarks (Bridge -> libtorch)");
    writeln("warmup=", WarmupIters, " timed=", TimedIters);
    writeln("device=", Device);
    writeln();

    if Device == "gpu" {
        Bridge.useGPU();
        writeln("[ChAI] using CUDA:0; defaultDeviceId=",
                Bridge.defaultDeviceId());
    }

    var times: [0..#TimedIters] real(64);

    // matmul
    for sz in [64, 256, 1024] {
        var sizes: [0..#2] uint(32) = [sz: uint(32), sz: uint(32)];
        var a = new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), false));
        var b = new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), false));
        for wi in 1..WarmupIters {
            var c = new BridgeTensor(Bridge.matmul(a.handle, b.handle));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var c = new BridgeTensor(Bridge.matmul(a.handle, b.handle));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("matmul[" + sz:string + "x" + sz:string + "]", times);
    }

    // conv2d
    {
        var xs: [0..#4] uint(32) = [1: uint(32), 3: uint(32), 64: uint(32), 64: uint(32)];
        var ws: [0..#4] uint(32) = [16: uint(32), 3: uint(32), 3: uint(32), 3: uint(32)];
        var bs: [0..#1] uint(32) = [16: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 4: uint(32), false));
        var w = new BridgeTensor(bridgeRandn(c_ptrTo(ws), 4: uint(32), false));
        var b = new BridgeTensor(bridgeRandn(c_ptrTo(bs), 1: uint(32), false));
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(Bridge.conv2d(x.handle, w.handle, b.handle, 1: int(32), 1: int(32)));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(Bridge.conv2d(x.handle, w.handle, b.handle, 1: int(32), 1: int(32)));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("conv2d[1x3x64x64,k=3,oc=16]", times);
    }
    {
        var xs: [0..#4] uint(32) = [1: uint(32), 64: uint(32), 32: uint(32), 32: uint(32)];
        var ws: [0..#4] uint(32) = [128: uint(32), 64: uint(32), 3: uint(32), 3: uint(32)];
        var bs: [0..#1] uint(32) = [128: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 4: uint(32), false));
        var w = new BridgeTensor(bridgeRandn(c_ptrTo(ws), 4: uint(32), false));
        var b = new BridgeTensor(bridgeRandn(c_ptrTo(bs), 1: uint(32), false));
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(Bridge.conv2d(x.handle, w.handle, b.handle, 1: int(32), 1: int(32)));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(Bridge.conv2d(x.handle, w.handle, b.handle, 1: int(32), 1: int(32)));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("conv2d[1x64x32x32,k=3,oc=128]", times);
    }

    // layer_norm
    {
        var xs: [0..#3] uint(32) = [4: uint(32), 32: uint(32), 128: uint(32)];
        var ws: [0..#1] uint(32) = [128: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 3: uint(32), false));
        var w = new BridgeTensor(bridgeOnes(c_ptrTo(ws), 1: uint(32), false));
        var b = new BridgeTensor(bridgeZeros(c_ptrTo(ws), 1: uint(32), false));
        var normShape: [0..#1] uint(32) = [128: uint(32)];
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(bridgeLayerNorm(x.handle, c_ptrTo(normShape), 1: uint(32), w.handle, b.handle, 1.0e-5));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(bridgeLayerNorm(x.handle, c_ptrTo(normShape), 1: uint(32), w.handle, b.handle, 1.0e-5));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("layer_norm[4x32x128, last_dim=128]", times);
    }

    // softmax
    {
        var xs: [0..#3] uint(32) = [4: uint(32), 32: uint(32), 128: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 3: uint(32), false));
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(Bridge.softmax(x.handle, 2));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(Bridge.softmax(x.handle, 2));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("softmax[4x32x128, dim=-1]", times);
    }

    // SDPA
    {
        var qkvSizes: [0..#4] uint(32) = [4: uint(32), 8: uint(32), 32: uint(32), 64: uint(32)];
        var q = new BridgeTensor(bridgeRandn(c_ptrTo(qkvSizes), 4: uint(32), false));
        var k = new BridgeTensor(bridgeRandn(c_ptrTo(qkvSizes), 4: uint(32), false));
        var v = new BridgeTensor(bridgeRandn(c_ptrTo(qkvSizes), 4: uint(32), false));
        var nilBT: bridge_tensor_t;
        nilBT.impl = nil;
        nilBT.was_freed = false;
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(bridgeScaledDotProductAttention(q.handle, k.handle, v.handle, nilBT, 0.0, false));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(bridgeScaledDotProductAttention(q.handle, k.handle, v.handle, nilBT, 0.0, false));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("sdpa[B=4,H=8,L=32,D=64]", times);
    }

    // relu / gelu
    {
        var xs: [0..#2] uint(32) = [1024: uint(32), 1024: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 2: uint(32), false));
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(Bridge.relu(x.handle));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(Bridge.relu(x.handle));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("relu[1024x1024]", times);

        for wi in 1..WarmupIters {
            var y = new BridgeTensor(Bridge.gelu(x.handle));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(Bridge.gelu(x.handle));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("gelu[1024x1024]", times);
    }

    // linear
    {
        var xs: [0..#3] uint(32) = [4: uint(32), 32: uint(32), 128: uint(32)];
        var ws: [0..#2] uint(32) = [512: uint(32), 128: uint(32)];
        var bs: [0..#1] uint(32) = [512: uint(32)];
        var x = new BridgeTensor(bridgeRandn(c_ptrTo(xs), 3: uint(32), false));
        var w = new BridgeTensor(bridgeRandn(c_ptrTo(ws), 2: uint(32), false));
        var b = new BridgeTensor(bridgeRandn(c_ptrTo(bs), 1: uint(32), false));
        for wi in 1..WarmupIters {
            var y = new BridgeTensor(bridgeLinear(x.handle, w.handle, b.handle));
        }
        for i in 0..#TimedIters {
            Bridge.cudaSync();
            var sw = startSw();
            var y = new BridgeTensor(bridgeLinear(x.handle, w.handle, b.handle));
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        reportTimes("linear[4x32x128 -> 512]", times);
    }

    writeln();
    writeln("done");
}
