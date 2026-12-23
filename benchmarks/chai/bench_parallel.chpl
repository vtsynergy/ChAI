// ChAI single-locale parallelism microbenchmark.
//
// Runs N independent GPT models, each doing full training steps, concurrently in
// one coforall on one GPU, and compares aggregate training throughput with a
// serial baseline (N models back to back) in the same binary.
//
// The coforall drives N model front-ends from N tasks in one process with no
// global interpreter lock, so host-side dispatch overlaps across tasks and keeps a
// launch-bound GPU busy. The Python twin (bench_parallel.py) has to use threads
// (front-end serialized by the GIL) or one process and CUDA context per model.
// With -sUseStream=false all kernels share the default stream, so the run shows
// front-end overlap filling GPU idle gaps, not concurrent kernel execution.
//
// Thread safety: main sets the device once with Bridge.useGPU() before the
// coforall, and tasks only read the process-wide default device. Do not use
// useThreadGPU here: it is OS-thread-local and unsafe under Chapel task migration.
// Each task owns its model, optimizer, inputs and BridgeTensor handles, so there
// is no double free, and per-model autograd graphs make concurrent backward() safe.
//
// GPT config matches benchmarks/profile/profile_gpt.sh.
//
// Build:  bash ./chai_build.sh benchmarks/chai/bench_parallel.chpl bench_parallel --no-bridge
// Run  :  build/bench_parallel -sN=8 -sDevice=gpu -sEmbDim=512 -sNHead=8 -sNumLayers=4 -sDimFf=2048

use BridgeLM;          // BridgeGPT, re-exports Bridge and BridgeLayers
use CTypes;
use Time;
use Math;
use IO;

config const N           = 4;          // number of independent models
config const Device      = "gpu";      // "cpu" | "gpu"
config const NumIters    = 30;         // timed steps per model
config const WarmupIters  = 10;
config const AdamMode    = "pertensor"; // "pertensor" | "fused"
config const UseStream   = true;       // give each task its own CUDA stream
config const NumStreams  = 0;          // bounded stream pool size (0 = one stream per task = N)
config const Mode        = "train";    // "train" (fwd+bwd+opt) | "forward" (no_grad inference)
config const RunSerial   = true;       // also run the serial baseline (false for one model per process)
config const ReportMem   = false;      // print CUDA allocator peak (allocated/reserved) after the parallel run
config const Tag         = "";         // free-form label echoed into output

// GPT dims: EmbDim=512 NHead=8 NumLayers=4 DimFf=2048 Vocab=512 B=16 L=128
config const Batch     = 16;
config const SeqLen    = 128;
config const EmbDim    = 512;          // dModel
config const NHead     = 8;
config const NumLayers = 4;
config const DimFf     = 2048;
config const Vocab     = 512;
config const MaxLen    = 512;          // must be >= SeqLen

// input/reshape helpers (from bench_models.chpl)
proc randLabels(n: int, numClasses: int): owned BridgeTensor {
    var labels: [0..#n] int(64);
    for i in 0..#n do labels[i] = (i % numClasses): int(64);
    var sizes: [0..#1] uint(32) = [n: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(labels): c_ptr(int(64)), c_ptrTo(sizes), 1: uint(32)));
}
proc randIndices(B: int, L: int, vocab: int): owned BridgeTensor {
    var idx: [0..#(B * L)] int(64);
    for i in 0..#(B * L) do idx[i] = (i % vocab): int(64);
    var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(
        c_ptrToConst(idx): c_ptr(int(64)), c_ptrTo(sizes), 2: uint(32)));
}
proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}
proc makeOptimizer(const ref params: [] bridge_tensor_t, lr: real(64)): owned BridgeOptimizer {
    select AdamMode {
        when "fused"     do return new FusedAdam(params, lr=lr): owned BridgeOptimizer;
        when "pertensor" do return new Adam(params, lr=lr): owned BridgeOptimizer;
        otherwise do halt("unknown AdamMode: " + AdamMode);
    }
}
proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

// Shared monotonic clock: tasks read it to record when their timed loop begins
// and ends, so the aggregate window = max(end) - min(start) across tasks. Read
// only (never mutated after start), so concurrent reads from tasks are safe.
var G: stopwatch;

// One independent GPT: build and warm up (untimed), then run NumIters full
// training steps. Writes the timed-loop seconds into timedElapsed[slot] and the
// shared-clock start/end stamps into tStart[slot]/tEnd[slot].
proc trainOneModel(slot: int, ref timedElapsed: [] real(64),
                   ref tStart: [] real(64), ref tEnd: [] real(64)) {
    // Give this task its own CUDA stream so its kernels can run concurrently
    // with other tasks' kernels instead of serializing on the shared default
    // stream. Held for the whole task; the step is a straight sequence of extern
    // calls, so the task does not migrate OS threads and the thread-local stream
    // selection holds.
    var streamG: c_ptr(void) = nil;
    if UseStream && Device == "gpu" {
        // A bounded pool of about N/2 streams keeps most of the peak throughput
        // while cutting per-stream allocator memory. 0 uses that default policy;
        // a positive value sets the pool size explicitly.
        const k = if NumStreams <= 0 then max(1, N/2) else NumStreams;
        streamG = Bridge.pushStreamIndexed(slot, k);
    }

    var model = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead,
                              numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen,
                              dropoutP=0.0, training=true);
    var idx    = randIndices(Batch, SeqLen, Vocab);
    var target = randLabels(Batch * SeqLen, Vocab);
    var params = collectParamsArray(model);
    var opt    = makeOptimizer(params, 1.0e-3);

    // "forward" = no_grad inference (no autograd engine); "train" = full step.
    if Mode == "forward" then Bridge.setGradEnabled(false);

    for wi in 1..WarmupIters {
        if Mode == "forward" {
            var o = model.forward(idx.borrow(), Batch, SeqLen);
        } else {
            opt.zeroGrad();
            var o = model.forward(idx.borrow(), Batch, SeqLen);
            var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), target.borrow());
            loss.backward(); opt.step();
        }
    }
    Bridge.cudaSync();

    const s0 = G.elapsed();
    var sw = new stopwatch(); sw.start();
    for i in 0..#NumIters {
        if Mode == "forward" {
            var o = model.forward(idx.borrow(), Batch, SeqLen);
        } else {
            opt.zeroGrad();
            var o = model.forward(idx.borrow(), Batch, SeqLen);
            var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
            var loss = crossEntropyLoss(flat.borrow(), target.borrow());
            loss.backward(); opt.step();
        }
    }
    Bridge.cudaSync();
    sw.stop();
    const s1 = G.elapsed();

    if Mode == "forward" then Bridge.setGradEnabled(true);

    timedElapsed[slot] = sw.elapsed();   // seconds, timed loop only
    tStart[slot] = s0;
    tEnd[slot]   = s1;

    if streamG != nil then Bridge.popStream(streamG);
}

proc aggThroughput(windowSec: real(64)): (real(64), real(64)) {
    const steps = (N * NumIters): real(64);
    return (steps / windowSec, steps * Batch * SeqLen / windowSec);  // (steps/s, tok/s)
}

proc main() {
    writeln("=== ChAI PARALLEL GPT benchmark ===  tag=", Tag);
    writeln("N=", N, "  device=", Device, "  B=", Batch, " L=", SeqLen,
            " dModel=", EmbDim, " nHead=", NHead, " layers=", NumLayers,
            " ff=", DimFf, " vocab=", Vocab);
    writeln("warmup=", WarmupIters, " timed=", NumIters, " adam=", AdamMode);
    if Device == "gpu" {
        Bridge.useGPU();   // process-wide default = CUDA:0 for all tasks, set once before coforall
        writeln("[ChAI] defaultDeviceId=", Bridge.defaultDeviceId(),
                "  numCudaDevices=", Bridge.numCudaDevices());
    } else {
        Bridge.useCPU();
    }

    G.clear(); G.start();   // start the shared clock

    // Serial baseline: N models one after another (optional).
    var serTimed: [0..#N] real(64) = 0.0;
    var serWindow = 0.0, serSteps = 0.0, serTok = 0.0;
    if RunSerial {
        var serS: [0..#N] real(64);
        var serE: [0..#N] real(64);
        for t in 0..#N do trainOneModel(t, serTimed, serS, serE);
        serWindow = (max reduce serE) - (min reduce serS);   // = sum of timed loops (sequential)
        const st = aggThroughput(serWindow);
        serSteps = st(0); serTok = st(1);
    }

    // Parallel: N models concurrently in one coforall.
    var parTimed: [0..#N] real(64);
    var parS: [0..#N] real(64);
    var parE: [0..#N] real(64);
    coforall t in 0..#N with (ref parTimed, ref parS, ref parE) {
        trainOneModel(t, parTimed, parS, parE);
    }
    const parWindow = (max reduce parE) - (min reduce parS);    // concurrent timed window
    const (parSteps, parTok) = aggThroughput(parWindow);
    const parMaxTimed = max reduce parTimed;
    const parMinTimed = min reduce parTimed;

    if ReportMem && Device == "gpu" {
        var allocMB = 0, reservedMB = 0;
        Bridge.cudaMemStatsMB(allocMB, reservedMB);
        writeln("MEMSTATS tag=", Tag, " N=", N, " stream=", UseStream, " numstreams=", NumStreams,
                " alloc_mb=", allocMB, " reserved_mb=", reservedMB);
    }

    // Report
    writeln();
    writeln("RESULT tag=", Tag, " N=", N, " dModel=", EmbDim, " layers=", NumLayers,
            " adam=", AdamMode, " stream=", UseStream, " mode=", Mode);
    if RunSerial {
        writeln("SERIAL   agg_steps_s=", fmt(serSteps), " agg_tok_s=", fmt(serTok),
                " window_ms=", fmt(serWindow*1.0e3));
    }
    writeln("PARALLEL agg_steps_s=", fmt(parSteps), " agg_tok_s=", fmt(parTok),
            " window_ms=", fmt(parWindow*1.0e3),
            " maxtask_ms=", fmt(parMaxTimed*1.0e3),
            " mintask_ms=", fmt(parMinTimed*1.0e3));
    if RunSerial {
        writeln("SPEEDUP  parallel/serial=", fmt(serWindow/parWindow), "x",
                "   (ideal=", N, "x)");
        writeln("EFFIC    per_task=", fmt((serWindow/parWindow)/N));
    }
    writeln("=== DONE tag=", Tag, " N=", N, " ===");
}
