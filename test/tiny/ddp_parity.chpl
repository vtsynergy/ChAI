// Correctness of ChAI's distributed data-parallel training (lib/BridgeDist.chpl).
//
// One Chapel task per GPU (or one process per GPU under torchrun or srun), each a
// DDP rank with its own model replica. Every rank builds the same global batch
// (seeded Chapel RNG, no torch RNG), trains on its slice, and checks:
//   1. gradient equivalence (models without BatchNorm): the DDP-averaged gradients
//      equal those of a reference replica on one GPU (same weights) that runs the
//      global batch rank slice by rank slice, every step; also the mean DDP loss vs
//      the reference loss;
//   2. replica consistency: after `Steps` optimizer steps all ranks hold
//      bit-identical parameters, and BatchNorm buffers are identical right after
//      DDP's pre-forward broadcast;
//   3. small buckets (bucketCapMB = 0.05) exercise many buckets and the
//      Reducer's bucket rebuild after the first iteration.
// TF32 is off so the comparison is fp32 against fp32.
use Bridge;
use BridgeLayers;
use BridgeDist;
use BridgeIO;
use BridgeVision;
use BridgeZoo;
use BridgeMLP;
use BridgeViT;
use BridgeLM;
use CTypes;
use Random;

config const NGPUs = 0;          // 0 = all visible GPUs
config const Steps = 4;
config const LocalBatch = 4;
config const TolGrad = 1e-4;     // relative L2, DDP grads vs single-GPU grads
config const TolLoss = 1e-4;     // relative, mean DDP loss vs reference loss
config const PerStep = true;     // print the grad difference of every step
config const Engine = "c10d";    // DDP engine under test: "c10d" (libtorch Reducer) or "native" (Chapel)
config const Graphs = false;     // check the DDP step captured once as a CUDA graph and replayed
config const GraphWarmup = 11;   // eager steps before capture (c10d's Reducer needs >= 11)
config const GraphBucketMB = 0.0;        // > 0: bucket cap of the CUDA-graph checks (several buckets)
var ThreadsLaunch = false;       // ranks are tasks of one process (thread-local capture)

var nFail: atomic int;

proc check(pg: borrowed ProcessGroup, name: string, what: string, v: real, tol: real) {
    if pg.rank != 0 then return;
    const ok = v <= tol && v == v;
    if !ok then nFail.add(1);
    writeln("  ", if ok then "ok  " else "FAIL", " ", name, " ", what, " = ", v, "  (tol ", tol, ")");
}

proc labelsT(n: int, classes: int, s: int): owned BridgeTensor {
    var lab: [0..#n] int(64);
    for i in 0..#n do lab[i] = ((i * 7 + s * 3) % classes): int(64);
    var sizes: [0..#1] uint(32) = [n: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(c_ptrTo(lab), c_ptrTo(sizes), 1: uint(32)));
}
proc tokensT(rows: int, L: int, vocab: int, s: int, shift: int): owned BridgeTensor {
    var idx: [0..#(rows * L)] int(64);
    for i in 0..#(rows * L) do idx[i] = ((i * 13 + s * 5 + shift) % vocab): int(64);
    var sizes: [0..#2] uint(32) = [rows: uint(32), L: uint(32)];
    return new BridgeTensor(bridgeFromBlobInt64(c_ptrTo(idx), c_ptrTo(sizes), 2: uint(32)));
}
proc sliceRows(const ref t: owned BridgeTensor, r: int, b: int): owned BridgeTensor do
    return new BridgeTensor(bridgeSlice(t.handle, 0, r * b, (r + 1) * b, 1));
proc reshapeT(const ref t: owned BridgeTensor, shape: ?k*int): owned BridgeTensor {
    var sizes: [0..#k] int(64);
    for i in 0..#k do sizes[i] = shape(i): int(64);
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), k: uint(32)));
}
proc gradRelDiff(ref a: [] bridge_tensor_t, ref b: [] bridge_tensor_t): real {
    var ga = new BridgeTensor(bridgeGradsFlat(tensorsPtr(a), a.size: c_int));
    var gb = new BridgeTensor(bridgeGradsFlat(tensorsPtr(b), b.size: c_int));
    return bridgeRelDiff(ga.handle, gb.handle);
}

// Reference gradient on this GPU: the n rank slices of the global batch run one
// after another, B samples each as on the ranks, and each loss is scaled by 1/n so
// autograd accumulates the average. One pass over all n x B samples would use other
// kernels, and a ReLU input within rounding of zero could switch sign and push ViT
// past the 1e-4 tolerance with no engine error. Returns the mean of the n losses.
proc visionReference(ref refm, ref ropt, const ref xg: owned BridgeTensor, const ref yg: owned BridgeTensor,
                     n: int, B: int): real {
    ropt.zeroGrad();
    var lossSum = 0.0;
    for k in 0..<n {
        var x = sliceRows(xg, k, B), y = sliceRows(yg, k, B);
        var o = refm.forward(x.borrow(), B);
        var l = crossEntropyLoss(o.borrow(), y.borrow());
        var scaled = new BridgeTensor(bridgeMulScalar(l.handle, 1.0 / n));
        scaled.backward();
        lossSum += l.item(): real;
    }
    return lossSum / n;
}

proc seqReference(ref refm, ref ropt, const ref ig: owned BridgeTensor, const ref tg: owned BridgeTensor,
                  n: int, B: int, L: int, vocab: int): real {
    ropt.zeroGrad();
    var lossSum = 0.0;
    for k in 0..<n {
        var idx = sliceRows(ig, k, B), tgt = sliceRows(tg, k, B);
        var o = refm.forward(idx.borrow(), B, L);
        var o2 = reshapeT(o, (B * L, vocab)), t2 = reshapeT(tgt, (B * L,));
        var l = crossEntropyLoss(o2.borrow(), t2.borrow());
        var scaled = new BridgeTensor(bridgeMulScalar(l.handle, 1.0 / n));
        scaled.backward();
        lossSum += l.item(): real;
    }
    return lossSum / n;
}

// Vision models: forward(x[B,C,H,W], B) -> [B, classes].
// pg: c10d group used by the checks themselves; eng: the engine's group (pg, or
// an NcclComm for the Chapel-native engine)
proc checkVision(pg: borrowed ProcessGroup, eng, ref model, ref refm, name: string,
                 gradEquiv: bool, C: int, H: int, W: int, classes: int,
                 bucketMB: real = 0.0) {
    const n = pg.worldSize, r = pg.rank, B = LocalBatch;
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var rparams = collectParamsArray(refm), rbufs = collectBuffersIfAny(refm);
    var ddp = newDDP(eng, params, bufs, bucketCapMB=bucketMB);
    copyTensors(rparams, params);               // reference starts from rank 0's weights
    copyTensors(rbufs, bufs);
    var opt = new Adam(params, lr=1.0e-3);
    var ropt = new Adam(rparams, lr=1.0e-3);
    var maxGrad = 0.0, maxLoss = 0.0, maxBuf = 0.0;
    for s in 0..<Steps {
        var data: [0..#(n * B * C * H * W)] real(32);
        fillRandom(data, 1000 + s);
        var xg = new BridgeTensor(createBridgeTensorWithShape(data, (n * B, C, H, W)));
        if ChannelsLast then xg = new BridgeTensor(bridgeToChannelsLast(xg.handle));
        var yg = labelsT(n * B, classes, s);
        var x = sliceRows(xg, r, B), y = sliceRows(yg, r, B);

        opt.zeroGrad();
        ddp.preForward();
        maxBuf = max(maxBuf, pg.maxDivergence(bufs));
        var o = model.forward(x.borrow(), B);
        ddp.postForward();
        var loss = crossEntropyLoss(o.borrow(), y.borrow());
        ddp.backward(loss);
        const lossAvg = pg.allReduceSum(loss.item(): real) / n;

        if gradEquiv {
            // compare at identical weights every step: otherwise the two Adam
            // trajectories drift apart and later steps measure that drift
            copyTensors(rparams, params);
            const rlv = visionReference(refm, ropt, xg, yg, n, B);
            const gd = pg.allReduceMax(gradRelDiff(params, rparams));
            if r == 0 && PerStep then writeln("    ", name, " step ", s, " grad rel diff ", gd);
            maxGrad = max(maxGrad, gd);
            maxLoss = max(maxLoss, abs(lossAvg - rlv) / abs(rlv));
            ropt.step();
        }
        opt.step();
    }
    const tag = name + (if bucketMB > 0.0 then " (" + bucketMB:string + " MB buckets, " +
                        ddp.numBuckets():string + " buckets)" else "");
    if gradEquiv {
        check(pg, tag, "grad rel diff vs 1-GPU global batch", maxGrad, TolGrad);
        check(pg, tag, "loss rel diff vs 1-GPU global batch", maxLoss, TolLoss);
    }
    if bufs.size > 0 then check(pg, tag, "buffer divergence after pre-forward", maxBuf, 0.0);
    check(pg, tag, "param divergence across ranks after " + Steps:string + " steps",
          pg.maxDivergence(params), 0.0);
}

// Language model: forward(idx[B,L], B, L) -> [B, L, vocab]; next-token targets.
proc checkSeq(pg: borrowed ProcessGroup, eng, ref model, ref refm, name: string, vocab: int, L: int) {
    const n = pg.worldSize, r = pg.rank, B = LocalBatch;
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var rparams = collectParamsArray(refm), rbufs = collectBuffersIfAny(refm);
    var ddp = newDDP(eng, params, bufs);
    copyTensors(rparams, params);
    copyTensors(rbufs, bufs);
    var opt = new Adam(params, lr=1.0e-3);
    var ropt = new Adam(rparams, lr=1.0e-3);
    var maxGrad = 0.0, maxLoss = 0.0;
    for s in 0..<Steps {
        var ig = tokensT(n * B, L, vocab, s, 0), tg = tokensT(n * B, L, vocab, s, 1);
        var idx = sliceRows(ig, r, B), tgt = sliceRows(tg, r, B);

        opt.zeroGrad();
        ddp.preForward();
        var o = model.forward(idx.borrow(), B, L);
        ddp.postForward();
        var o2 = reshapeT(o, (B * L, vocab)), t2 = reshapeT(tgt, (B * L,));
        var loss = crossEntropyLoss(o2.borrow(), t2.borrow());
        ddp.backward(loss);
        const lossAvg = pg.allReduceSum(loss.item(): real) / n;

        copyTensors(rparams, params);           // identical weights every step (see checkVision)
        const rlv = seqReference(refm, ropt, ig, tg, n, B, L, vocab);
        const gd = pg.allReduceMax(gradRelDiff(params, rparams));
        if r == 0 && PerStep then writeln("    ", name, " step ", s, " grad rel diff ", gd);
        maxGrad = max(maxGrad, gd);
        maxLoss = max(maxLoss, abs(lossAvg - rlv) / abs(rlv));
        ropt.step();
        opt.step();
    }
    check(pg, name, "grad rel diff vs 1-GPU global batch", maxGrad, TolGrad);
    check(pg, name, "loss rel diff vs 1-GPU global batch", maxLoss, TolLoss);
    check(pg, name, "param divergence across ranks after " + Steps:string + " steps",
          pg.maxDivergence(params), 0.0);
}

// Graph mode: the DDP step (zero grad, buffer broadcast, forward, loss,
// backward with gradient averaging) is captured once and replayed every step,
// with fixed inputs (a replay reads the captured buffers) and the optimizer
// step outside the graph. After each replay the averaged gradients must equal
// those of the reference replica (visionReference, seqReference).
proc checkVisionGraph(pg: borrowed ProcessGroup, eng, ref model, ref refm, name: string,
                      C: int, H: int, W: int, classes: int) {
    const n = pg.worldSize, r = pg.rank, B = LocalBatch;
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var rparams = collectParamsArray(refm), rbufs = collectBuffersIfAny(refm);
    var ddp = newDDP(eng, params, bufs, bucketCapMB=GraphBucketMB, captureReady=true);
    copyTensors(rparams, params);
    copyTensors(rbufs, bufs);
    var opt = new Adam(params, lr=1.0e-3);
    var ropt = new Adam(rparams, lr=1.0e-3);
    var data: [0..#(n * B * C * H * W)] real(32);
    fillRandom(data, 1000);
    var xg = new BridgeTensor(createBridgeTensorWithShape(data, (n * B, C, H, W)));
    if ChannelsLast then xg = new BridgeTensor(bridgeToChannelsLast(xg.handle));
    var yg = labelsT(n * B, classes, 0);
    var x = sliceRows(xg, r, B), y = sliceRows(yg, r, B);
    var loss: owned BridgeTensor? = nil;
    proc fwdBwd() {
        opt.zeroGrad();
        ddp.preForward();
        var o = model.forward(x.borrow(), B);
        ddp.postForward();
        var l = crossEntropyLoss(o.borrow(), y.borrow());
        ddp.backward(l);
        loss = l;
    }
    for 1..GraphWarmup do fwdBwd();
    Bridge.cudaSync();
    var g = new CudaGraph();
    if ThreadsLaunch then g.captureBeginThreadLocal(); else g.captureBegin();
    fwdBwd();
    g.captureEnd();
    Bridge.cudaSync();
    var maxGrad = 0.0, maxLoss = 0.0;
    for s in 0..<Steps {
        g.replay();
        const lossAvg = pg.allReduceSum(loss!.item(): real) / n;
        copyTensors(rparams, params);
        const rlv = visionReference(refm, ropt, xg, yg, n, B);
        const gd = pg.allReduceMax(gradRelDiff(params, rparams));
        if r == 0 && PerStep then writeln("    ", name, " [graph] step ", s, " grad rel diff ", gd);
        maxGrad = max(maxGrad, gd);
        maxLoss = max(maxLoss, abs(lossAvg - rlv) / abs(rlv));
        ropt.step();
        opt.step();
    }
    const tag = name + " [CUDA graph, " + ddp.numBuckets():string + " buckets]";
    check(pg, tag, "grad rel diff vs 1-GPU global batch", maxGrad, TolGrad);
    check(pg, tag, "loss rel diff vs 1-GPU global batch", maxLoss, TolLoss);
    check(pg, tag, "param divergence across ranks after " + Steps:string + " steps",
          pg.maxDivergence(params), 0.0);
}

proc checkSeqGraph(pg: borrowed ProcessGroup, eng, ref model, ref refm, name: string, vocab: int, L: int) {
    const n = pg.worldSize, r = pg.rank, B = LocalBatch;
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var rparams = collectParamsArray(refm), rbufs = collectBuffersIfAny(refm);
    var ddp = newDDP(eng, params, bufs, bucketCapMB=GraphBucketMB, captureReady=true);
    copyTensors(rparams, params);
    copyTensors(rbufs, bufs);
    var opt = new Adam(params, lr=1.0e-3);
    var ropt = new Adam(rparams, lr=1.0e-3);
    var ig = tokensT(n * B, L, vocab, 0, 0), tg = tokensT(n * B, L, vocab, 0, 1);
    var idx = sliceRows(ig, r, B), tgt = sliceRows(tg, r, B);
    var t2 = reshapeT(tgt, (B * L,));
    var loss: owned BridgeTensor? = nil;
    proc fwdBwd() {
        opt.zeroGrad();
        ddp.preForward();
        var o = model.forward(idx.borrow(), B, L);
        ddp.postForward();
        var o2 = reshapeT(o, (B * L, vocab));
        var l = crossEntropyLoss(o2.borrow(), t2.borrow());
        ddp.backward(l);
        loss = l;
    }
    for 1..GraphWarmup do fwdBwd();
    Bridge.cudaSync();
    var g = new CudaGraph();
    if ThreadsLaunch then g.captureBeginThreadLocal(); else g.captureBegin();
    fwdBwd();
    g.captureEnd();
    Bridge.cudaSync();
    var maxGrad = 0.0, maxLoss = 0.0;
    for s in 0..<Steps {
        g.replay();
        const lossAvg = pg.allReduceSum(loss!.item(): real) / n;
        copyTensors(rparams, params);
        const rlv = seqReference(refm, ropt, ig, tg, n, B, L, vocab);
        const gd = pg.allReduceMax(gradRelDiff(params, rparams));
        if r == 0 && PerStep then writeln("    ", name, " [graph] step ", s, " grad rel diff ", gd);
        maxGrad = max(maxGrad, gd);
        maxLoss = max(maxLoss, abs(lossAvg - rlv) / abs(rlv));
        ropt.step();
        opt.step();
    }
    const tag = name + " [CUDA graph, " + ddp.numBuckets():string + " buckets]";
    check(pg, tag, "grad rel diff vs 1-GPU global batch", maxGrad, TolGrad);
    check(pg, tag, "loss rel diff vs 1-GPU global batch", maxLoss, TolLoss);
    check(pg, tag, "param divergence across ranks after " + Steps:string + " steps",
          pg.maxDivergence(params), 0.0);
}

proc runGraphChecks(pg: borrowed ProcessGroup, eng) {
    {
        var m = new MLP(3 * 32 * 32, 128, 10, true), rm = new MLP(3 * 32 * 32, 128, 10, true);
        checkVisionGraph(pg, eng, m, rm, "MLP", 3, 32, 32, 10);
    }
    {
        var m = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true), rm = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true);
        checkVisionGraph(pg, eng, m, rm, "ViT", 3, 32, 32, 10);
    }
    {
        var m = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                              maxLen=64, dropoutP=0.0, training=true);
        var rm = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                               maxLen=64, dropoutP=0.0, training=true);
        checkSeqGraph(pg, eng, m, rm, "GPT", 128, 32);
    }
    pg.barrier();
}

proc runChecks(pg: borrowed ProcessGroup, eng) {
    if Graphs { runGraphChecks(pg, eng); return; }
    {
        var m = new MLP(3 * 32 * 32, 128, 10, true), rm = new MLP(3 * 32 * 32, 128, 10, true);
        checkVision(pg, eng, m, rm, "MLP", true, 3, 32, 32, 10);
    }
    {
        var m = new MLP(3 * 32 * 32, 128, 10, true), rm = new MLP(3 * 32 * 32, 128, 10, true);
        checkVision(pg, eng, m, rm, "MLP", true, 3, 32, 32, 10, bucketMB=0.05);
    }
    {
        var m = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true), rm = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true);
        checkVision(pg, eng, m, rm, "ViT", true, 3, 32, 32, 10);
    }
    {
        var m = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                              maxLen=64, dropoutP=0.0, training=true);
        var rm = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                               maxLen=64, dropoutP=0.0, training=true);
        checkSeq(pg, eng, m, rm, "GPT", 128, 32);
    }
    {
        var m = new ResNetBasic(2, 2, 2, 2, 10, true, true), rm = new ResNetBasic(2, 2, 2, 2, 10, true, true);
        checkVision(pg, eng, m, rm, "ResNet-18", false, 3, 32, 32, 10, bucketMB=1.0);
    }
    pg.barrier();
}

proc main() {
    bridgeSetTf32(false);
    const (isProc, l) = procLaunch();
    if isProc {
        // one rank per process (torchrun --no-python / srun); rank 0 reports
        if l.worldSize < 2 then halt("ddp_parity needs at least 2 ranks");
        if l.rank == 0 then
            writeln("ddp_parity: ", l.worldSize, " ranks (one process per GPU), Engine=", Engine, " Graphs=", Graphs, " FuseOps=", FuseOps,
                    " ChannelsLast=", ChannelsLast, " LocalBatch=", LocalBatch, " Steps=", Steps);
        var store = procStore(l);
        var pg = new ProcessGroup(store.borrow(), l.rank, l.worldSize, device=l.localRank);
        if Engine == "native" {
            var comm = new NcclComm(store.borrow(), l.rank, l.worldSize, device=l.localRank);
            runChecks(pg.borrow(), comm.borrow());
        } else {
            runChecks(pg.borrow(), pg.borrow());
        }
        const fails = pg.allReduceSum(nFail.read(): real);
        if l.rank == 0 {
            if fails == 0 then writeln("DDP PARITY PASSED");
            else writeln("DDP PARITY FAILED (", fails: int, " checks)");
        }
        if fails != 0 then exit(1);
        return;
    }
    const n = if NGPUs > 0 then NGPUs else Bridge.numCudaDevices();
    if n < 2 then halt("ddp_parity needs at least 2 GPUs, found ", n);
    writeln("ddp_parity: ", n, " ranks (one Chapel task per GPU), Engine=", Engine, " Graphs=", Graphs, " FuseOps=", FuseOps,
            " ChannelsLast=", ChannelsLast, " LocalBatch=", LocalBatch, " Steps=", Steps);
    var store = new DistStore();
    ThreadsLaunch = true;
    coforall r in 0..<n do serial {
        // serial: see benchmarks/chai/bench_models_ddp.chpl (a rank's forall,
        // e.g. fillRandom, would queue work behind ranks blocked in NCCL)
        var pg = new ProcessGroup(store.borrow(), r, n, device=r);
        if Engine == "native" {
            var comm = new NcclComm(store.borrow(), r, n, device=r);
            runChecks(pg.borrow(), comm.borrow());
        } else {
            runChecks(pg.borrow(), pg.borrow());
        }
    }
    if nFail.read() == 0 then writeln("DDP PARITY PASSED");
    else { writeln("DDP PARITY FAILED (", nFail.read(), " checks)"); exit(1); }
}
