// ChAI host-dispatch parallelism microbenchmark. N tasks each issue a long stream
// of ops. Chapel's coforall dispatches them in parallel (no GIL), while the threads
// of the Python twin (bench_dispatch.py) serialize on the GIL. Reports aggregate
// dispatch throughput (ops/s) against a serial baseline.
//
// Op selects what is stressed:
//   Op=add_inplace : in-place a += alpha*b, no tensor allocation, so dispatch only.
//   Op=matmul      : c = a@b, allocates and frees an output each iteration, so
//                    dispatch plus the global caching-allocator mutex. The
//                    difference from add_inplace is the allocator-lock cost.
//
// Each task gets its own CUDA stream so kernels can overlap. Run under
// PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync to relieve the allocator lock.
//
// Build: bash ./chai_build.sh benchmarks/chai/bench_dispatch.chpl bench_dispatch --no-bridge
// Run  : build/bench_dispatch -sN=8 -sDevice=gpu -sOp=add_inplace -sDim=256 -sOpsPerTask=20000

use Bridge;
use CTypes;
use Time;
use Math;
use Sort;
use IO;

config const N          = 4;
config const Device     = "gpu";
config const Op         = "add_inplace";  // "add_inplace" | "matmul"
config const Dim        = 256;            // square tensor dimension
config const OpsPerTask  = 20000;         // ops each task issues in the timed loop
config const WarmupOps   = 200;
config const UseStream   = true;
config const Tag         = "";

proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

var G: stopwatch;

proc dispatchTask(slot: int, ref timed: [] real(64),
                  ref tS: [] real(64), ref tE: [] real(64)) {
    var streamG: c_ptr(void) = nil;
    if UseStream && Device == "gpu" then streamG = Bridge.pushStream();

    var sizes: [0..#2] uint(32) = [Dim: uint(32), Dim: uint(32)];
    var a = new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), false));
    var b = new BridgeTensor(bridgeRandn(c_ptrTo(sizes), 2: uint(32), false));

    // warmup
    for i in 1..WarmupOps {
        if Op == "matmul" { var c = new BridgeTensor(matmul(a.handle, b.handle)); }
        else              { bridgeAddInplace(a.handle, b.handle, 1.0e-4); }
    }
    Bridge.cudaSync();

    const s0 = G.elapsed();
    var sw = new stopwatch(); sw.start();
    for i in 0..#OpsPerTask {
        if Op == "matmul" { var c = new BridgeTensor(matmul(a.handle, b.handle)); }
        else              { bridgeAddInplace(a.handle, b.handle, 1.0e-4); }
    }
    Bridge.cudaSync();
    sw.stop();
    const s1 = G.elapsed();

    timed[slot] = sw.elapsed();
    tS[slot] = s0;
    tE[slot] = s1;
    if streamG != nil then Bridge.popStream(streamG);
}

proc main() {
    writeln("=== ChAI HOST-DISPATCH microbench === tag=", Tag);
    writeln("N=", N, " device=", Device, " op=", Op, " dim=", Dim,
            " opsPerTask=", OpsPerTask, " stream=", UseStream);
    if Device == "gpu" then Bridge.useGPU(); else Bridge.useCPU();

    G.clear(); G.start();

    var sT, sS, sE: [0..#N] real(64);
    for t in 0..#N do dispatchTask(t, sT, sS, sE);
    const serWin = (max reduce sE) - (min reduce sS);

    var pT, pS, pE: [0..#N] real(64);
    coforall t in 0..#N with (ref pT, ref pS, ref pE) do
        dispatchTask(t, pT, pS, pE);
    const parWin = (max reduce pE) - (min reduce pS);

    const totalOps = (N * OpsPerTask): real(64);
    writeln();
    writeln("RESULT tag=", Tag, " N=", N, " op=", Op, " dim=", Dim, " stream=", UseStream);
    writeln("SERIAL   ops_s=", fmt(totalOps/serWin), " window_ms=", fmt(serWin*1.0e3));
    writeln("PARALLEL ops_s=", fmt(totalOps/parWin), " window_ms=", fmt(parWin*1.0e3),
            " maxtask_ms=", fmt((max reduce pT)*1.0e3), " mintask_ms=", fmt((min reduce pT)*1.0e3));
    writeln("SPEEDUP  parallel/serial=", fmt(serWin/parWin), "x   (ideal=", N, "x)");
    writeln("=== DONE tag=", Tag, " N=", N, " ===");
}
