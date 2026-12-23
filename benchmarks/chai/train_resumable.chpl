// Resumable real-data training for all model families, ChAI side. Uses
// per-tensor Adam, as the PyTorch side (benchmarks/pytorch/train_long.py) does.
// Checkpoints parameters, BatchNorm buffers, Adam state and step periodically
// and on a requeue sentinel, and resumes from a checkpoint. Logs instantaneous
// and steady-state throughput (tok/s for LM/RNN, img/s for vision) and loss.
//
//   Model in {gpt, lstm, gru, resnet50, alexnet}
//   LM/RNN data: -sTrainBin/-sMetaTxt token stream (enwik8). Vision: CIFAR .bin.

use Bridge;
use BridgeLayers;
use BridgeVision;
use BridgeRNN;
use BridgeLM;
use BridgeIO;
use CTypes;
use Time;
use IO;
use Random;
use FileSystem;

config const Model = "gpt";
config const DataDir = "";
config const TrainBin = "enwik8_train.bin";
config const MetaTxt = "enwik8_meta.txt";
config const CheckpointPath = "ckpt";
config const ResumeFrom = "";
config const CheckpointEvery = 1000;
config const LogEvery = 100;
config const MaxSteps = 100_000_000;
config const MaxSeconds = 1.0e9;
config const Device = "gpu";
config const Seed = 1234;

// LM / RNN
config const Batch = 32;
config const SeqLen = 256;
config const DModel = 512; // GPT d_model / RNN embedding
config const NHead = 8;
config const NumLayers = 6;
config const DimFf = 2048;
config const Hidden = 1024; // RNN hidden
// Vision
config const NumClasses = 10;
config const ImgSize = 32; // CIFAR native
config const AlexResize = 224; // AlexNet trains on CIFAR resized to this
config const AlexPool = 6;
config const Lr: real(64) = 3.0e-4;

proc cstr(s: string): c_ptr(uint(8)) do return c_ptrToConst(s): c_ptr(uint(8));

proc readMeta(path: string): (int, int) {
    var f = try! open(path, ioMode.r);
    var r = try! f.reader(locking=false);
    const s = try! r.readAll(string);
    var toks = s.strip().split(" ");
    return (try! (toks[0].strip(): int), try! (toks[1].strip(): int));
}
proc readInt64Bin(path: string, n: int): [0..#n] int(64) {
    var buf: [0..#n] int(64);
    var f = try! open(path, ioMode.r);
    var r = try! f.reader(locking=false, deserializer=new binaryDeserializer(endianness.little));
    try! r.readBinary(buf);
    return buf;
}
proc readF32Bin(path: string, n: int): [0..#n] real(32) {
    var buf: [0..#n] real(32);
    var f = try! open(path, ioMode.r);
    var r = try! f.reader(locking=false, deserializer=new binaryDeserializer(endianness.little));
    try! r.readBinary(buf);
    return buf;
}
proc writeStep(path: string, step: int) {
    var f = try! open(path, ioMode.cw);
    var w = try! f.writer(locking=false);
    try! w.writeln(step);
}
proc readStepFile(path: string): int {
    var f = try! open(path, ioMode.r);
    var r = try! f.reader(locking=false);
    return try! (((try! r.readAll(string)).strip()): int);
}

proc saveCkpt(prefix: string, step: int, ref params: [] bridge_tensor_t,
              optHandle: bridge_optimizer_t, ref bufs: [] bridge_tensor_t) {
    bridgeSaveTensors(c_ptrTo(params), params.size: uint(32), cstr(prefix + ".params"));
    if bufs.size > 0 then
        bridgeSaveTensors(c_ptrTo(bufs), bufs.size: uint(32), cstr(prefix + ".buffers"));
    bridgeSaveOptimizer(optHandle, cstr(prefix + ".opt"));
    writeStep(prefix + ".meta", step);
}
proc tryResume(prefix: string, ref params: [] bridge_tensor_t,
               optHandle: bridge_optimizer_t, ref bufs: [] bridge_tensor_t): int {
    if prefix == "" || !exists(prefix + ".params") then return 0;
    bridgeLoadTensorsInto(c_ptrTo(params), params.size: uint(32), cstr(prefix + ".params"));
    if bufs.size > 0 && exists(prefix + ".buffers") then
        bridgeLoadTensorsInto(c_ptrTo(bufs), bufs.size: uint(32), cstr(prefix + ".buffers"));
    if exists(prefix + ".opt") then bridgeLoadOptimizer(optHandle, cstr(prefix + ".opt"));
    var s = 0;
    if exists(prefix + ".meta") then s = readStepFile(prefix + ".meta");
    writeln("[resume] loaded '", prefix, "' at step ", s);
    return s;
}

// shared training driver state
record Trainer {
    var step: int;
    var trainStart: real(64);
    var lastLogTime: real(64);
    var lastLogStep: int;
    var measureStart: real(64); // set after first interval (exclude warmup)
    var measureStartStep: int;
    var measuring: bool;
}

proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
    var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
    return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
}

// LM (GPT / RNN)
proc trainLM(isRnn: bool, useGru: bool) {
    const (vocabSize, nTok) = readMeta(DataDir + "/" + MetaTxt);
    writeln("[data] vocab=", vocabSize, " tokens=", nTok);
    var data = readInt64Bin(DataDir + "/" + TrainBin, nTok);

    var gpt = if isRnn then nil: owned BridgeGPT? else
              new BridgeGPT(vocabSize=vocabSize, dModel=DModel, nHead=NHead, numLayers=NumLayers,
                            dimFf=DimFf, maxLen=SeqLen, dropoutP=0.0, training=true): owned BridgeGPT?;
    var rnn = if isRnn then
              new BridgeRNNLM(vocabSize=vocabSize, embDim=DModel, hiddenSize=Hidden,
                              numLayers=NumLayers, useGru=useGru, training=true): owned BridgeRNNLM?
              else nil: owned BridgeRNNLM?;

    var params = if isRnn then collectParamsArray(rnn!) else collectParamsArray(gpt!);
    var opt = new Adam(params, lr=Lr);
    var noBufs: [0..#0] bridge_tensor_t;
    writeln("[model] ", Model, " params=", params.size);

    var step = tryResume(ResumeFrom, params, opt.handle, noBufs);
    var rng = new randomStream(real(64), Seed + step);
    const BL = Batch * SeqLen;
    var inBuf: [0..#BL] int(64);
    var tgtBuf: [0..#BL] int(64);
    var inSizes: [0..#2] uint(32) = [Batch: uint(32), SeqLen: uint(32)];
    var tgtSizes: [0..#1] uint(32) = [BL: uint(32)];

    const trainStart = timeSinceEpoch().totalSeconds();
    var lastT = trainStart; var lastS = step;
    var measT = trainStart; var measS = step; var measuring = false;
    const sentinel = CheckpointPath + ".requeue";

    while step < MaxSteps {
        for b in 0..#Batch {
            const start = (rng.next() * (nTok - SeqLen - 1): real(64)): int;
            for t in 0..#SeqLen { inBuf[b*SeqLen+t] = data[start+t]; tgtBuf[b*SeqLen+t] = data[start+t+1]; }
        }
        var inp = new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(inBuf): c_ptr(int(64)), c_ptrTo(inSizes), 2: uint(32)));
        var tgt = new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(tgtBuf): c_ptr(int(64)), c_ptrTo(tgtSizes), 1: uint(32)));
        opt.zeroGrad();
        var logits = if isRnn then rnn!.forward(inp.borrow(), Batch) else gpt!.forward(inp.borrow(), Batch, SeqLen);
        var flat = reshape2(logits.borrow(), BL, vocabSize);
        var loss = crossEntropyLoss(flat.borrow(), tgt.borrow());
        loss.backward();
        opt.step();
        step += 1;
        if step % LogEvery == 0 {
            Bridge.cudaSync();
            const now = timeSinceEpoch().totalSeconds();
            if !measuring { measuring = true; measT = now; measS = step; }
            const instTps = (step - lastS): real(64) * BL / (now - lastT);
            const avgTps = if step > measS then (step - measS): real(64) * BL / (now - measT) else instTps;
            try! writef("[step %i] elapsed=%.1dr s  loss=%.4dr  inst=%.0dr tok/s  avg=%.0dr tok/s\n",
                        step, now - trainStart, loss.item(), instTps, avgTps);
            if step == LogEvery then writeln("[mem] peak CUDA = ", bridgeCudaMaxMemAllocated()/1024/1024, " MiB");
            try! stdout.flush();
            lastT = now; lastS = step;
            if now - trainStart >= MaxSeconds { saveCkpt(CheckpointPath, step, params, opt.handle, noBufs); writeln("[time] exit"); return; }
        }
        if step % CheckpointEvery == 0 { saveCkpt(CheckpointPath, step, params, opt.handle, noBufs); writeln("[checkpoint] step ", step); }
        if exists(sentinel) { saveCkpt(CheckpointPath, step, params, opt.handle, noBufs); remove(sentinel); writeln("[requeue] exit"); return; }
    }
    saveCkpt(CheckpointPath, step, params, opt.handle, noBufs);
    writeln("[done] step ", step);
}

// Vision (ResNet50 / AlexNet)
proc trainVision(isResnet: bool) {
    const (nImg, nCls) = readMeta(DataDir + "/cifar_meta.txt");
    writeln("[data] images=", nImg, " classes=", nCls);
    const px = 3 * ImgSize * ImgSize;
    var imgData = readF32Bin(DataDir + "/cifar_train.bin", nImg * px);
    var lblData = readInt64Bin(DataDir + "/cifar_labels.bin", nImg);

    var resnet = if isResnet then new ResNet50(numClasses=NumClasses, cifar=true, training=true): owned ResNet50? else nil: owned ResNet50?;
    var alex = if isResnet then nil: owned AlexNet? else new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool, dropoutP=0.0, training=true): owned AlexNet?;

    var params = if isResnet then collectParamsArray(resnet!) else collectParamsArray(alex!);
    var bufs = if isResnet then collectBuffersArray(resnet!) else collectBuffersArray(alex!);
    var opt = new Adam(params, lr=Lr);
    writeln("[model] ", Model, " params=", params.size, " buffers=", bufs.size);

    var step = tryResume(ResumeFrom, params, opt.handle, bufs);
    var rng = new randomStream(real(64), Seed + step);
    var inBuf: [0..#(Batch * px)] real(32);
    var lblBuf: [0..#Batch] int(64);
    var inSizes: [0..#4] uint(32) = [Batch: uint(32), 3: uint(32), ImgSize: uint(32), ImgSize: uint(32)];
    var lblSizes: [0..#1] uint(32) = [Batch: uint(32)];

    const trainStart = timeSinceEpoch().totalSeconds();
    var lastT = trainStart; var lastS = step;
    var measT = trainStart; var measS = step; var measuring = false;
    const sentinel = CheckpointPath + ".requeue";

    while step < MaxSteps {
        for b in 0..#Batch {
            const idx = (rng.next() * (nImg - 1): real(64)): int;
            for j in 0..#px do inBuf[b*px + j] = imgData[idx*px + j];
            lblBuf[b] = lblData[idx];
        }
        var x0 = new BridgeTensor(bridgeFromBlobCopy(c_ptrToConst(inBuf): c_ptr(real(32)), c_ptrTo(inSizes), 4: uint(32), false));
        var tgt = new BridgeTensor(bridgeFromBlobInt64(c_ptrToConst(lblBuf): c_ptr(int(64)), c_ptrTo(lblSizes), 1: uint(32)));
        const doLog = ((step + 1) % LogEvery == 0);
        var lossVal: real(32) = 0.0;
        opt.zeroGrad();
        if isResnet {
            var logits = resnet!.forward(x0.borrow(), Batch);
            var loss = crossEntropyLoss(logits.borrow(), tgt.borrow());
            loss.backward();
            if doLog then lossVal = loss.item();
        } else {
            // AlexNet trains on CIFAR resized to its native resolution.
            var xr = new BridgeTensor(resize(x0.handle, AlexResize: int(32), AlexResize: int(32)));
            var logits = alex!.forward(xr.borrow(), Batch);
            var loss = crossEntropyLoss(logits.borrow(), tgt.borrow());
            loss.backward();
            if doLog then lossVal = loss.item();
        }
        opt.step();
        step += 1;
        if step % LogEvery == 0 {
            Bridge.cudaSync();
            const now = timeSinceEpoch().totalSeconds();
            if !measuring { measuring = true; measT = now; measS = step; }
            const instIps = (step - lastS): real(64) * Batch / (now - lastT);
            const avgIps = if step > measS then (step - measS): real(64) * Batch / (now - measT) else instIps;
            try! writef("[step %i] elapsed=%.1dr s  loss=%.4dr  inst=%.0dr img/s  avg=%.0dr img/s\n",
                        step, now - trainStart, lossVal, instIps, avgIps);
            if step == LogEvery then writeln("[mem] peak CUDA = ", bridgeCudaMaxMemAllocated()/1024/1024, " MiB");
            try! stdout.flush();
            lastT = now; lastS = step;
            if now - trainStart >= MaxSeconds { saveCkpt(CheckpointPath, step, params, opt.handle, bufs); writeln("[time] exit"); return; }
        }
        if step % CheckpointEvery == 0 { saveCkpt(CheckpointPath, step, params, opt.handle, bufs); writeln("[checkpoint] step ", step); }
        if exists(sentinel) { saveCkpt(CheckpointPath, step, params, opt.handle, bufs); remove(sentinel); writeln("[requeue] exit"); return; }
    }
    saveCkpt(CheckpointPath, step, params, opt.handle, bufs);
    writeln("[done] step ", step);
}

proc main() {
    if DataDir == "" then halt("set -sDataDir");
    if Device == "gpu" then Bridge.useGPU();
    select Model {
        when "gpt" do trainLM(false, false);
        when "lstm" do trainLM(true, false);
        when "gru" do trainLM(true, true);
        when "resnet50" do trainVision(true);
        when "alexnet" do trainVision(false);
        otherwise do halt("unknown Model: " + Model);
    }
}
