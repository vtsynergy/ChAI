// Chapel-driven DDP prototype checks, one locale per node, one rank per GPU.
//   smoke      1 GPU: one MLP, 2 steps, the overlapped backward against a 1-GPU reference
//   parity     MLP (25 MB and 0.05 MB buckets), ViT, GPT: DDP-averaged gradients against a reference replica
//              on one GPU that runs the global batch rank slice by rank slice, every step; ResNet-18 (BatchNorm):
//              replicas stay bit-identical
//   race       GPT, raceSteps steps, gradients against the reference every step, no optimizer step; with
//              legacySignal the issuer polls the legacy readiness signal (count reaches 0, event recorded after);
//              raceDelayMaxMicroseconds injects a random delay between the count-down and the event record
//   placement  MLP and GPT, 2 steps each, for the issuer-placement check (Chapel GPU kernels, copies and
//              device arrays; GPT's constructor runs ChAI's one GPU-eligible loop, the forall in
//              BridgeLM's sinusoidalPositionalEncoding)
//   bnparity   ResNet-18 (BatchNorm) from the weights and batch stream dumped by
//              benchmarks/pytorch/ddp_bn_parity.py, bnSteps steps; per-rank losses go to bnCsvOut in that
//              script's format, for its loss-curve comparison against PyTorch DDP
// Every step of every rank is written to csvOut (when set): losses, gradient differences, issue times and
// the cores of the issuer, the backward thread and the hooks (CPU placement probe), with sourceHash.
// issuerPlacement: "host" runs each rank task on its locale's CPU with the device bound in C++ (NcclComm
// creation binds the task's thread); "gpu" runs it inside on here.gpus[i].
// Results are gathered in arrays on locale 0 and compared there (no extra collective).
use Bridge;
use BridgeLayers;
use BridgeDist;
use BridgeVision;
use BridgeZoo;
use BridgeMLP;
use BridgeViT;
use BridgeLM;
use CTypes;
use Random;
use GpuDiagnostics;
use IO;
use List;
use BridgeIO;
use ChapelDDP;

config const testName = "parity";
config const issuerPlacement = "host";
config const gpusPerLocale = 0;            // 0: every GPU of the locale
config const Steps = 4;
config const LocalBatch = 4;
config const TolGrad = 1e-4;               // relative L2, DDP gradients against the 1-GPU reference
config const TolLoss = 1e-4;               // relative, mean DDP loss against the reference loss
config const PerStep = true;
config const countGpuWork = true;          // Chapel's own GPU kernels and copies (GpuDiagnostics)
config const raceSteps = 300;
config const legacySignal = false;
config const raceDelayMaxMicroseconds = 0;
config const raceVocab = 512, raceModelWidth = 512, raceHeads = 8, raceLayers = 4, raceFeedForward = 2048;
config const raceSequence = 128, raceLocalBatch = 16;
config const raceBucketMB = 1.0;
config const bnDir = "";
config const bnSteps = 200;
config const bnLocalBatch = 32;
config const bnBatches = 50;
config const bnCsvOut = "";
config const csvOut = "";
config const sourceHash = "";
config const jobId = "";
// LibTorch seed, set once per process before the rank tasks start: ranks initialize their weights on their own
// GPU, from that GPU's generator, so concurrent ranks do not change each other's draws and runs repeat
config const seed = 0;

const checkNames = if testName == "parity" then ["MLP", "MLP small buckets", "ViT", "GPT", "ResNet-18"]
                   else if testName == "race" then ["GPT race"]
                   else if testName == "placement" then ["MLP", "GPT"]
                   else if testName == "bnparity" then ["ResNet-18 vs PyTorch DDP"]
                   else ["MLP"];
const checkCount = checkNames.size;
const stepsPerCheck = if testName == "race" then raceSteps else if testName == "parity" then Steps
                      else if testName == "bnparity" then bnSteps else 2;

record CheckResult {
    var gradientChecked: bool;
    var steps: int;
    var maxGradientDifference: real;
    var failedSteps: int;
    var parameterDivergence: real;
    var buckets: int;
    var bucketsIssued: int;
    var issuedBeforeBackwardEnd: int;
    var largestIssueLagMilliseconds: real;
}

// one rank's step: the loss, the gradient difference against the reference (-1: not compared) and what the
// issuer did
record StepRow {
    var loss: real;
    var gradientDifference: real = -1.0;
    var report: IssueReport;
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

// rank 0's parameters broadcast into scratch tensors, then compared with this rank's
proc parameterDivergence(comm: borrowed NcclComm, ref params: [] bridge_tensor_t,
                         ref scratch: [] bridge_tensor_t): real {
    copyTensors(scratch, params);
    comm.broadcast(scratch, 0);
    var largest = 0.0;
    for i in params.domain do largest = max(largest, bridgeRelDiff(params[i], scratch[i]));
    return largest;
}

// The reference gradient of the parity test, as in test/tiny/ddp_parity.chpl: on this GPU, the n rank slices of
// the global batch one after another, B samples each as on the ranks, each loss scaled by 1/n so that autograd
// accumulates the average. One pass over all n x B samples would use other kernels, where a ReLU input within
// rounding of zero can switch sign and push ViT past 1e-4 with no engine involved. The race test keeps the whole
// global batch. Each returns the mean loss.
proc sequenceReference(ref referenceModel, const ref tokens: owned BridgeTensor, const ref targets: owned BridgeTensor,
                       n: int, B: int, sequence: int, vocab: int): real {
    if testName == "race" {
        var referenceLogits = referenceModel.forward(tokens.borrow(), n * B, sequence);
        var flatReference = reshapeT(referenceLogits, (n * B * sequence, vocab));
        var flatAllTargets = reshapeT(targets, (n * B * sequence,));
        var referenceLoss = crossEntropyLoss(flatReference.borrow(), flatAllTargets.borrow());
        referenceLoss.backward();
        return referenceLoss.item(): real;
    }
    var lossSum = 0.0;
    for k in 0..<n {
        var sliceTokens = sliceRows(tokens, k, B), sliceTargets = sliceRows(targets, k, B);
        var logits = referenceModel.forward(sliceTokens.borrow(), B, sequence);
        var flatLogits = reshapeT(logits, (B * sequence, vocab)), flatTargets = reshapeT(sliceTargets, (B * sequence,));
        var loss = crossEntropyLoss(flatLogits.borrow(), flatTargets.borrow());
        var scaled = new BridgeTensor(bridgeMulScalar(loss.handle, 1.0 / n));
        scaled.backward();
        lossSum += loss.item(): real;
    }
    return lossSum / n;
}

proc imageReference(ref referenceModel, const ref images: owned BridgeTensor, const ref labels: owned BridgeTensor,
                    n: int, B: int): real {
    var lossSum = 0.0;
    for k in 0..<n {
        var sliceImages = sliceRows(images, k, B), sliceLabels = sliceRows(labels, k, B);
        var logits = referenceModel.forward(sliceImages.borrow(), B);
        var loss = crossEntropyLoss(logits.borrow(), sliceLabels.borrow());
        var scaled = new BridgeTensor(bridgeMulScalar(loss.handle, 1.0 / n));
        scaled.backward();
        lossSum += loss.item(): real;
    }
    return lossSum / n;
}

// One check on one rank. isSequence: forward(idx[B,L], B, L) and next-token targets; otherwise
// forward(x[B,C,H,W], B) on 3x32x32 images with 10 classes.
proc runCheck(place: RankPlace, comm: borrowed NcclComm, checkIndex: int, param isSequence: bool,
              ref model, ref referenceModel, gradientChecked: bool, bucketMB: real, steps: int,
              optimizerSteps: bool, localBatch: int, vocab: int, sequence: int,
              ref results: [] CheckResult, ref stepRows: [] StepRow, ref referenceLosses: [] real) {
    const n = place.worldSize, r = place.rank, B = localBatch;
    const C = 3, H = 32, W = 32, classes = 10;
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var referenceParams = collectParamsArray(referenceModel);
    var ddp = new NativeDDP(comm, params, bufs, bucketCapMB=bucketMB);
    bridgeNativeDdpSetRaceTest(ddp.h, legacySignal, raceDelayMaxMicroseconds: int(64));
    copyTensors(referenceParams, params);
    var optimizer = new Adam(params, lr=1.0e-3);
    var referenceOptimizer = new Adam(referenceParams, lr=1.0e-3);
    const strategy = new DDPStrategy(bucketMB);
    var result = new CheckResult(gradientChecked=gradientChecked, steps=steps, buckets=ddp.numBuckets());
    for s in 0..<steps {
        optimizer.zeroGrad();
        ddp.preForward();
        var lossValue = 0.0;
        var report: IssueReport;
        if isSequence {
            var tokens = tokensT(n * B, sequence, vocab, s, 0), targets = tokensT(n * B, sequence, vocab, s, 1);
            var localTokens = sliceRows(tokens, r, B), localTargets = sliceRows(targets, r, B);
            var logits = model.forward(localTokens.borrow(), B, sequence);
            ddp.postForward();
            var flatLogits = reshapeT(logits, (B * sequence, vocab)), flatTargets = reshapeT(localTargets, (B * sequence,));
            var loss = crossEntropyLoss(flatLogits.borrow(), flatTargets.borrow());
            report = overlappedBackward(ddp.borrow(), loss.borrow(), place.localGpu, strategy);
            lossValue = loss.item(): real;
            result.bucketsIssued += report.buckets;
            result.issuedBeforeBackwardEnd += report.issuedBeforeBackwardEnd;
            result.largestIssueLagMilliseconds = max(result.largestIssueLagMilliseconds,
                                                     report.largestIssueLagMilliseconds);
            if gradientChecked {
                copyTensors(referenceParams, params);
                referenceOptimizer.zeroGrad();
                const referenceLoss = sequenceReference(referenceModel, tokens, targets, n, B, sequence, vocab);
                if r == 0 && s < referenceLosses.domain.dim(1).size then
                    referenceLosses[checkIndex, s] = referenceLoss;
            }
        } else {
            var data: [0..#(n * B * C * H * W)] real(32);
            fillRandom(data, 1000 + s);
            var images = new BridgeTensor(createBridgeTensorWithShape(data, (n * B, C, H, W)));
            if ChannelsLast then images = new BridgeTensor(bridgeToChannelsLast(images.handle));
            var labels = labelsT(n * B, classes, s);
            var localImages = sliceRows(images, r, B), localLabels = sliceRows(labels, r, B);
            var logits = model.forward(localImages.borrow(), B);
            ddp.postForward();
            var loss = crossEntropyLoss(logits.borrow(), localLabels.borrow());
            report = overlappedBackward(ddp.borrow(), loss.borrow(), place.localGpu, strategy);
            lossValue = loss.item(): real;
            result.bucketsIssued += report.buckets;
            result.issuedBeforeBackwardEnd += report.issuedBeforeBackwardEnd;
            result.largestIssueLagMilliseconds = max(result.largestIssueLagMilliseconds,
                                                     report.largestIssueLagMilliseconds);
            if gradientChecked {
                copyTensors(referenceParams, params);
                referenceOptimizer.zeroGrad();
                const referenceLoss = imageReference(referenceModel, images, labels, n, B);
                if r == 0 && s < referenceLosses.domain.dim(1).size then
                    referenceLosses[checkIndex, s] = referenceLoss;
            }
        }
        var row = new StepRow(loss=lossValue, report=report);
        if gradientChecked {
            const difference = gradRelDiff(params, referenceParams);
            row.gradientDifference = difference;
            result.maxGradientDifference = max(result.maxGradientDifference, difference);
            if !(difference <= TolGrad) then result.failedSteps += 1;
            if r == 0 && PerStep && testName != "race" then
                writeln("    ", checkNames[checkIndex], " step ", s, " rank 0 grad rel diff ", difference);
            if optimizerSteps then referenceOptimizer.step();
        }
        if optimizerSteps then optimizer.step();
        if s < stepRows.domain.dim(2).size then stepRows[r, checkIndex, s] = row;
    }
    result.parameterDivergence = parameterDivergence(comm, params, referenceParams);
    results[r, checkIndex] = result;
}

// ResNet-18 with BatchNorm, from the weights and batch stream of benchmarks/pytorch/ddp_bn_parity.py --mode
// dump: rank r trains on rows [r * B, (r + 1) * B) of global batch step mod bnBatches, as PyTorch DDP does in
// that script; Adam lr 1e-3 (ChAI's per-tensor Adam, matched by PyTorch's foreach=False, fused=False)
proc runBatchNormCheck(place: RankPlace, comm: borrowed NcclComm, checkIndex: int,
                       ref results: [] CheckResult, ref stepRows: [] StepRow) {
    const n = place.worldSize, r = place.rank, B = bnLocalBatch;
    if bnDir == "" then halt("bnparity needs --bnDir");
    var model = new ResNetBasic(2, 2, 2, 2, 10, true, true);
    loadModelParams(model, bnDir);
    loadModelBuffers(model, bnDir);
    var scratchModel = new ResNetBasic(2, 2, 2, 2, 10, true, true);
    var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
    var scratch = collectParamsArray(scratchModel);
    // default 25 MB buckets, as PyTorch DDP's default
    var ddp = new NativeDDP(comm, params, bufs);
    var optimizer = new Adam(params, lr=1.0e-3);
    const strategy = new DDPStrategy();
    const globalBatch = n * B;
    var imageDims = [globalBatch, 3, 32, 32], labelDims = [globalBatch];
    var images: list(owned BridgeTensor), labels: list(owned BridgeTensor);
    for k in 0..<bnBatches {
        var allImages = loadTensorBin(bnDir + "/xb_" + k:string + ".bin", imageDims, false);
        var allLabels = loadInt64Bin(bnDir + "/yb_" + k:string + ".bin", labelDims);
        images.pushBack(sliceRows(allImages, r, B));
        labels.pushBack(sliceRows(allLabels, r, B));
    }
    var result = new CheckResult(gradientChecked=false, steps=bnSteps, buckets=ddp.numBuckets());
    for s in 0..<bnSteps {
        const k = s % bnBatches;
        optimizer.zeroGrad();
        ddp.preForward();
        var logits = model.forward(images[k].borrow(), B);
        ddp.postForward();
        var loss = crossEntropyLoss(logits.borrow(), labels[k].borrow());
        const report = overlappedBackward(ddp.borrow(), loss.borrow(), place.localGpu, strategy);
        result.bucketsIssued += report.buckets;
        result.issuedBeforeBackwardEnd += report.issuedBeforeBackwardEnd;
        result.largestIssueLagMilliseconds = max(result.largestIssueLagMilliseconds, report.largestIssueLagMilliseconds);
        const lossValue = loss.item(): real;
        optimizer.step();
        if s < stepRows.domain.dim(2).size then stepRows[r, checkIndex, s] = new StepRow(loss=lossValue, report=report);
    }
    result.parameterDivergence = parameterDivergence(comm, params, scratch);
    results[r, checkIndex] = result;
}

proc writeStepCsv(path: string, worldSize: int, ref results: [] CheckResult, ref stepRows: [] StepRow) {
    var output = try! open(path, ioMode.cw).writer(locking=false);
    try! output.writeln("job_id,source_hash,test,check,issuer_placement,poll_mode,legacy_signal,race_delay_max_us,",
                        "race_bucket_mb,race_model_width,race_local_batch,seed,world_size,locales,rank,step,loss,",
                        "grad_rel_diff,buckets,issued_before_backward_end,largest_issue_lag_ms,backward_ms,",
                        "join_return_ms,issuer_cpu_before,issuer_cpu_after,backward_cpu_start,backward_cpu_end,",
                        "hook_cpu_lowest,hook_cpu_highest,hooks_on_issuer_cpu");
    for (r, checkIndex, s) in stepRows.domain {
        if s >= results[r, checkIndex].steps then continue;
        const row = stepRows[r, checkIndex, s];
        const report = row.report;
        try! output.writef("%s,%s,%s,%s,%s,%s,%i,%i,%.17r,%i,%i,%i,%i,%i,%i,%i,%.17r,%.17r,%i,%i,%.17r,%.17r,%.17r,%i,%i,%i,%i,%i,%i,%i\n",
                           jobId, sourceHash, testName, checkNames[checkIndex], issuerPlacement, pollMode,
                           legacySignal: int, raceDelayMaxMicroseconds, raceBucketMB, raceModelWidth, raceLocalBatch,
                           seed, worldSize, numLocales, r, s, row.loss, row.gradientDifference, report.buckets,
                           report.issuedBeforeBackwardEnd, report.largestIssueLagMilliseconds,
                           report.backwardMilliseconds, report.joinReturnMilliseconds, report.issuerCpuBefore,
                           report.issuerCpuAfter, report.backwardCpuStart, report.backwardCpuEnd,
                           report.hookCpuLowest, report.hookCpuHighest, report.hooksOnIssuerCpu);
    }
    try! output.close();
    writeln("wrote ", path);
}

// the format of benchmarks/pytorch/ddp_bn_parity.py (loss_hex left empty: the comparison uses the values)
proc writeBatchNormCsv(path: string, worldSize: int, ref stepRows: [] StepRow) {
    var output = try! open(path, ioMode.cw).writer(locking=false);
    try! output.writeln("label,engine,world_size,rank,step,loss,loss_hex,source_hash,job_id");
    for r in 0..<worldSize do
        for s in 0..<min(bnSteps, stepRows.domain.dim(2).size) do
            try! output.writef("chai,chai-prototype-ddp,%i,%i,%i,%.17r,,%s,%s\n", worldSize, r, s,
                               stepRows[r, 0, s].loss, sourceHash, jobId);
    try! output.close();
    writeln("wrote ", path);
}

proc runRank(place: RankPlace, ncclId: 128*uint(8), ref results: [] CheckResult, ref stepRows: [] StepRow,
             ref referenceLosses: [] real) {
    // binds this task's thread to the rank's GPU (and widens its core set)
    var comm = new NcclComm(ncclId, place.rank, place.worldSize, place.localGpu);
    const B = LocalBatch;
    if testName == "bnparity" {
        runBatchNormCheck(place, comm.borrow(), 0, results, stepRows);
    } else if testName == "race" {
        var model = new BridgeGPT(vocabSize=raceVocab, dModel=raceModelWidth, nHead=raceHeads,
                                  numLayers=raceLayers, dimFf=raceFeedForward, maxLen=raceSequence,
                                  dropoutP=0.0, training=true);
        var referenceModel = new BridgeGPT(vocabSize=raceVocab, dModel=raceModelWidth, nHead=raceHeads,
                                           numLayers=raceLayers, dimFf=raceFeedForward, maxLen=raceSequence,
                                           dropoutP=0.0, training=true);
        runCheck(place, comm.borrow(), 0, true, model, referenceModel, true, raceBucketMB, raceSteps, false,
                 raceLocalBatch, raceVocab, raceSequence, results, stepRows, referenceLosses);
    } else {
        {
            var model = new MLP(3 * 32 * 32, 128, 10, true), referenceModel = new MLP(3 * 32 * 32, 128, 10, true);
            runCheck(place, comm.borrow(), 0, false, model, referenceModel, true, 0.0, stepsPerCheck, true, B,
                     0, 0, results, stepRows, referenceLosses);
        }
        if testName == "placement" {
            var model = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                                      maxLen=64, dropoutP=0.0, training=true);
            var referenceModel = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                                               maxLen=64, dropoutP=0.0, training=true);
            runCheck(place, comm.borrow(), 1, true, model, referenceModel, true, 0.0, stepsPerCheck, true, B,
                     128, 32, results, stepRows, referenceLosses);
        }
        if testName == "parity" {
            {
                var model = new MLP(3 * 32 * 32, 128, 10, true), referenceModel = new MLP(3 * 32 * 32, 128, 10, true);
                runCheck(place, comm.borrow(), 1, false, model, referenceModel, true, 0.05, Steps, true, B,
                         0, 0, results, stepRows, referenceLosses);
            }
            {
                var model = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true);
                var referenceModel = new ViT(32, 4, 3, 64, 4, 2, 128, 10, true);
                runCheck(place, comm.borrow(), 2, false, model, referenceModel, true, 0.0, Steps, true, B,
                         0, 0, results, stepRows, referenceLosses);
            }
            {
                var model = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                                          maxLen=64, dropoutP=0.0, training=true);
                var referenceModel = new BridgeGPT(vocabSize=128, dModel=64, nHead=4, numLayers=2, dimFf=128,
                                                   maxLen=64, dropoutP=0.0, training=true);
                runCheck(place, comm.borrow(), 3, true, model, referenceModel, true, 0.0, Steps, true, B,
                         128, 32, results, stepRows, referenceLosses);
            }
            {
                // BatchNorm: per-GPU batch statistics differ from the global batch's, so no gradient
                // comparison; the replicas must stay bit-identical
                var model = new ResNetBasic(2, 2, 2, 2, 10, true, true);
                var referenceModel = new ResNetBasic(2, 2, 2, 2, 10, true, true);
                runCheck(place, comm.borrow(), 4, false, model, referenceModel, false, 1.0, Steps, true, B,
                         0, 0, results, stepRows, referenceLosses);
            }
        }
    }
    comm.barrier();
}

proc main() {
    if issuerPlacement != "host" && issuerPlacement != "gpu" then
        halt("issuerPlacement must be host or gpu, not ", issuerPlacement);
    const gpusHere = if gpusPerLocale > 0 then gpusPerLocale else here.gpus.size;
    for loc in Locales do
        if loc.gpus.size < gpusHere then halt("locale ", loc.id, " has ", loc.gpus.size, " GPUs, need ", gpusHere);
    const worldSize = numLocales * gpusHere;
    writeln("=== proto_ddp_parity test=", testName, " locales=", numLocales, " GPUs per locale=", gpusHere,
            " world=", worldSize, " issuerPlacement=", issuerPlacement, " pollMode=", pollMode,
            " legacySignal=", legacySignal, " raceDelayMaxMicroseconds=", raceDelayMaxMicroseconds,
            " steps per check=", stepsPerCheck, " seed=", seed, " ===");
    var results: [0..<worldSize, 0..<checkCount] CheckResult;
    const recordedSteps = min(stepsPerCheck, 1000);
    var stepRows: [0..<worldSize, 0..<checkCount, 0..<recordedSteps] StepRow;
    var referenceLosses: [0..<checkCount, 0..<recordedSteps] real;
    // per process, so on every locale
    coforall loc in Locales do on loc {
        bridgeSetTf32(false);
        bridgeManualSeed(seed);
    }
    const ncclId = createNcclId();
    if countGpuWork then startGpuDiagnostics();
    writeln("PLACEMENT WINDOW BEGIN");
    coforall loc in Locales with (ref results, ref stepRows, ref referenceLosses) do on loc {
        const localeId = here.id;
        // serial: a rank's own loops must not queue work on other workers, which run other ranks' tasks
        // blocked in NCCL (as in benchmarks/chai/bench_models_ddp.chpl)
        coforall localGpu in 0..<gpusHere with (ref results, ref stepRows, ref referenceLosses) do serial {
            const place = rankPlace(localeId, localGpu, gpusHere);
            if issuerPlacement == "gpu" {
                on here.gpus[localGpu] do runRank(place, ncclId, results, stepRows, referenceLosses);
            } else {
                runRank(place, ncclId, results, stepRows, referenceLosses);
            }
        }
    }
    writeln("PLACEMENT WINDOW END");
    if countGpuWork {
        stopGpuDiagnostics();
        const diagnostics = getGpuDiagnostics();
        for loc in Locales do
            writeln("CHAPEL GPU WORK locale ", loc.id, ": kernel launches ", diagnostics[loc.id].kernel_launch,
                    ", host to device ", diagnostics[loc.id].host_to_device, ", device to host ",
                    diagnostics[loc.id].device_to_host, ", device to device ", diagnostics[loc.id].device_to_device);
    }

    var failures = 0;
    for checkIndex in 0..<checkCount {
        const name = checkNames[checkIndex];
        var maxGradient = 0.0, maxDivergence = 0.0, failedSteps = 0, issued = 0, beforeEnd = 0;
        var largestLag = 0.0;
        for r in 0..<worldSize {
            const result = results[r, checkIndex];
            maxGradient = max(maxGradient, result.maxGradientDifference);
            maxDivergence = max(maxDivergence, result.parameterDivergence);
            failedSteps += result.failedSteps;
            issued += result.bucketsIssued;
            beforeEnd += result.issuedBeforeBackwardEnd;
            largestLag = max(largestLag, result.largestIssueLagMilliseconds);
        }
        const gradientChecked = results[0, checkIndex].gradientChecked;
        const steps = results[0, checkIndex].steps;
        const buckets = results[0, checkIndex].buckets;
        var maxLoss = 0.0;
        if gradientChecked {
            for s in 0..<min(steps, recordedSteps) {
                var mean = 0.0;
                for r in 0..<worldSize do mean += stepRows[r, checkIndex, s].loss;
                mean /= worldSize;
                maxLoss = max(maxLoss, abs(mean - referenceLosses[checkIndex, s]) / abs(referenceLosses[checkIndex, s]));
            }
        }
        const gradientOk = !gradientChecked || (maxGradient <= TolGrad && failedSteps == 0);
        const lossOk = !gradientChecked || maxLoss <= TolLoss;
        const divergenceOk = maxDivergence == 0.0;
        const issueOk = issued == worldSize * steps * buckets;
        const ok = gradientOk && lossOk && divergenceOk && issueOk;
        if !ok then failures += 1;
        writeln(if ok then "ok   " else "FAIL ", name, ": ", buckets, " buckets, ", steps, " steps, ", worldSize, " ranks");
        if gradientChecked then
            writeln("      grad rel diff vs 1-GPU global batch: max ", maxGradient, ", steps over ", TolGrad, ": ",
                    failedSteps, " of ", worldSize * steps, " rank-steps; loss rel diff max ", maxLoss);
        writeln("      parameter divergence across ranks: ", maxDivergence,
                "; buckets issued ", issued, " of ", worldSize * steps * buckets, ", before backward returned ",
                beforeEnd, "; largest issue lag ", largestLag, " ms (host time, readiness to issue)");
        if testName == "race" then
            writeln("RACE legacySignal=", legacySignal, " raceDelayMaxMicroseconds=", raceDelayMaxMicroseconds,
                    ": ", if ok then "PASS" else "FAIL", " (", failedSteps, " of ", worldSize * steps,
                    " rank-steps with wrong gradients)");
    }
    if csvOut != "" then writeStepCsv(csvOut, worldSize, results, stepRows);
    if testName == "bnparity" && bnCsvOut != "" then writeBatchNormCsv(bnCsvOut, worldSize, stepRows);
    writeln(if failures == 0 then "PROTO DDP PASSED" else "PROTO DDP FAILED (" + failures:string + " checks)");
    if failures != 0 then exit(1);
}
