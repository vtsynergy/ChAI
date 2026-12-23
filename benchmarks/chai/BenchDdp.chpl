// Code shared by the ChAI DDP benchmark programs: models, inputs, training step, timing and the CSV row.
//   benchmarks/chai/bench_models_ddp.chpl       one rank per task or per torchrun process (engines c10d, native)
//   dist_paper/proto/bench_chapel_ddp.chpl      Chapel-driven DDP, one locale per node (engine chapel)
// PyTorch twin: benchmarks/pytorch/bench_models_ddp.py. Each step is timed between two device syncs, and the
// step time is the maximum over ranks. -sBatch is the per-GPU batch. Rank 0 writes the harness row.
module BenchDdp {
    public use BridgeLayers;
    public use BridgeVision;
    public use BridgeZoo;
    public use BridgeDenseNet;
    public use BridgeSqueezeNet;
    public use BridgeGoogLeNet;
    public use BridgeNiN;
    public use BridgeMLP;
    public use BridgeViT;
    public use BridgeMLPMixer;
    public use BridgeBERT;
    public use BridgeLM;
    public use BridgeIO;
    public use BridgeDist;
    use CTypes;
    use IO;
    use Time;
    use Math;
    use Sort;
    use List;

    config const Model = "resnet50";
    config const NGPUs = 0;               // 0 = all visible
    config const Graphs = false;
    // "c10d": libtorch Reducer; "native": ChAI's own engine (BridgeDist.NativeDDP); "chapel": Chapel-driven DDP
    // (bench_chapel_ddp only)
    config const Engine = "c10d";
    config const NumIters = 50;
    config const WarmupIters = 20;
    config const AdamMode = "fused";
    config const BucketCapMB = 0.0;       // <= 0: DDP default (25 MB, first bucket 1 MB)
    config const BroadcastBuffers = true;
    config const ProfileRange = false;      // timed loop in cudaProfilerStart/Stop (nsys): every process (procs) or rank 0 (threads)
    config const Batch = 128;             // per GPU
    config const ImgH = 32;
    config const ImgW = 32;
    config const NumClasses = 10;
    config const Cifar = true;
    config const AlexPool = 6;
    config const VggPool = 7;
    config const VggBN = true;
    config const SeqLen = 256;
    config const Vocab = 512;
    config const EmbDim = 512;
    config const NumLayers = 8;
    config const NHead = 8;
    config const DimFf = 2048;
    config const MaxLen = 512;
    // "procs" when started one rank per process, "locales" under Chapel's multi-locale launcher
    var Launch = "threads";
    // harness contract: one header and one row, written by rank 0
    config const CsvOut = "";
    // per-step times in microseconds, max over ranks, in step order
    config const StepCsvOut = "";
    // >= 0: seed libtorch's generators before building the model (each program, once per process)
    config const Seed = -1;
    // loss parity (benchmarks/harness/loss_parity.py): LossSteps training steps run before the warm-up, and rank 0
    // writes their losses to LossCsvOut. InitDir holds the initial weights and the vision input, shared by every
    // setup. Labels are shifted by the rank, so a missing or wrong gradient average changes the losses.
    config const InitDir = "";
    config const LossCsvOut = "";
    config const LossSteps = 10;
    // the first steps of the run are timed on their own (first-step columns)
    param firstStepCount = 3;

    proc fmt(x: real(64)): string do return try! "%.2dr".format(x);

    // linear interpolation between order statistics (numpy's default); input sorted ascending
    proc quantile(const ref sortedTimes: [] real(64), fraction: real(64)): real(64) {
        const lastIndex = sortedTimes.size - 1;
        const position = lastIndex * fraction;
        const lowerIndex = floor(position): int;
        const upperIndex = min(lowerIndex + 1, lastIndex);
        const weight = position - lowerIndex;
        return sortedTimes[lowerIndex] + weight * (sortedTimes[upperIndex] - sortedTimes[lowerIndex]);
    }

    // full path of the first mapped library whose path contains libraryName, from /proc/self/maps
    proc mappedLibraryPath(libraryName: string): string {
        try {
            var mapsFile = open("/proc/self/maps", ioMode.r);
            var reader = mapsFile.reader(locking=false);
            for line in reader.lines(stripNewline=true) {
                var lastField = "";
                for field in line.split() do lastField = field;
                if lastField.count(libraryName) > 0 then return lastField;
            }
        } catch {
            return "";
        }
        return "";
    }

    proc writeLines(path: string, const ref lines: list(string)) {
        try! {
            var outputFile = open(path, ioMode.cw);
            var writer = outputFile.writer(locking=false);
            for line in lines do writer.writeln(line);
            writer.close();
            outputFile.close();
        }
    }

    proc randnInput(shape: ?dim*int): owned BridgeTensor {
        var sizes: [0..#dim] uint(32);
        for i in 0..#dim do sizes[i] = shape(i): uint(32);
        return new BridgeTensor(bridgeRandn(c_ptrTo(sizes), dim: uint(32), false));
    }
    proc visionInput(B: int, C: int, H: int, W: int): owned BridgeTensor {
        var x = randnInput((B, C, H, W));
        if ChannelsLast then return new BridgeTensor(bridgeToChannelsLast(x.handle));
        return x;
    }
    proc randLabels(n: int, numClasses: int, shift: int = 0): owned BridgeTensor {
        var labels: [0..#n] int(64);
        for i in 0..#n do labels[i] = ((i + shift) % numClasses): int(64);
        var sizes: [0..#1] uint(32) = [n: uint(32)];
        return new BridgeTensor(bridgeFromBlobInt64(c_ptrTo(labels), c_ptrTo(sizes), 1: uint(32)));
    }
    proc randIndices(B: int, L: int, vocab: int): owned BridgeTensor {
        var idx: [0..#(B * L)] int(64);
        for i in 0..#(B * L) do idx[i] = (i % vocab): int(64);
        var sizes: [0..#2] uint(32) = [B: uint(32), L: uint(32)];
        return new BridgeTensor(bridgeFromBlobInt64(c_ptrTo(idx), c_ptrTo(sizes), 2: uint(32)));
    }
    proc reshape2(const ref t: borrowed BridgeTensor, a: int, b: int): owned BridgeTensor {
        var sizes: [0..#2] int(64) = [a: int(64), b: int(64)];
        return new BridgeTensor(bridgeReshape(t.handle, c_ptrTo(sizes), 2: uint(32)));
    }
    // the tensors of a manifest written by loss_parity.py, copied into handles of the same order
    proc loadTensors(ref handles: [] bridge_tensor_t, manifestName: string) {
        const manifest = readManifest(InitDir + "/" + manifestName);
        if manifest.size != handles.size then
            halt(manifestName, " lists ", manifest.size, " tensors, the model has ", handles.size);
        for i in 0..#handles.size {
            var dims: [0..#manifest[i].dims.size] int;
            for j in 0..#dims.size do dims[j] = manifest[i].dims[j];
            var values = loadTensorBin(InitDir + "/" + manifest[i].name + ".bin", dims, false);
            bridgeCopyInto(handles[i], values.handle);
        }
    }
    proc visionInputFromFile(): owned BridgeTensor {
        var x = loadInputFloat(InitDir);
        if ChannelsLast then return new BridgeTensor(bridgeToChannelsLast(x.handle));
        return x;
    }
    proc makeOptimizer(const ref params: [] bridge_tensor_t, lr: real(64)): owned BridgeOptimizer {
        select AdamMode {
            when "fused"     do return new FusedAdam(params, lr=lr): owned BridgeOptimizer;
            when "pertensor" do return new Adam(params, lr=lr): owned BridgeOptimizer;
            otherwise do halt("unknown AdamMode: " + AdamMode);
        }
    }

    // Shared driver for one rank: DDP wrapper, warm-up, optional capture, timing,
    // max over ranks, report. isSeq selects the language-model step
    // (forward(idx, B, L) -> [B, L, Vocab], flattened for cross-entropy).
    // pg: ProcessGroup, NcclComm or ChapelRank (dist_paper/proto/ChapelDDP.chpl); its type selects the engine (newDDP)
    proc runRankModel(pg, ref model, param isSeq: bool) {
        const lossParity = LossCsvOut != "";
        const labelShift = if lossParity then pg.rank else 0;
        var inp = if isSeq then randIndices(Batch, SeqLen, Vocab)
                  else if InitDir != "" then visionInputFromFile()
                  else visionInput(Batch, 3, ImgH, ImgW);
        var target = if isSeq then randLabels(Batch * SeqLen, Vocab, labelShift) else randLabels(Batch, NumClasses, labelShift);
        const units = if isSeq then Batch * SeqLen else Batch;
        const unitLabel = if isSeq then "tok/s" else "img/s";
        var params = collectParamsArray(model), bufs = collectBuffersIfAny(model);
        if InitDir != "" {
            loadTensors(params, "params.txt");
            if bufs.size > 0 then loadTensors(bufs, "buffers.txt");
        }
        var ddp = newDDP(pg, params, bufs, bucketCapMB=BucketCapMB,
                         broadcastBuffers=BroadcastBuffers, captureReady=Graphs);
        var opt = makeOptimizer(params, 1.0e-3);

        // the loss is read back only when recordLoss is set (loss parity), never in a timed step
        proc stepOnce(param recordLoss: bool = false): real(64) {
            var lossValue = 0.0;
            opt.zeroGrad();
            ddp.preForward();
            if isSeq {
                var o = model.forward(inp.borrow(), Batch, SeqLen);
                ddp.postForward();
                var flat = reshape2(o.borrow(), Batch * SeqLen, Vocab);
                var loss = crossEntropyLoss(flat.borrow(), target.borrow());
                ddp.backward(loss);
                if recordLoss then lossValue = loss.item(): real(64);
            } else {
                var o = model.forward(inp.borrow(), Batch);
                ddp.postForward();
                var loss = crossEntropyLoss(o.borrow(), target.borrow());
                ddp.backward(loss);
                if recordLoss then lossValue = loss.item(): real(64);
            }
            opt.step();
            return lossValue;
        }

        if lossParity {
            var lossLines = new list(string);
            lossLines.pushBack("step,loss_mean,loss_rank0");
            for s in 0..<LossSteps {
                const lossValue = stepOnce(recordLoss=true);
                const meanLoss = pg.allReduceSum(lossValue) / pg.worldSize;
                lossLines.pushBack(try! "%i,%.9er,%.9er".format(s, meanLoss, lossValue));
            }
            if pg.rank == 0 then writeLines(LossCsvOut, lossLines);
        }

        const warm = if Graphs then max(WarmupIters, 11) else WarmupIters;   // DDP: >= 11 before capture
        var firstSteps: [0..<firstStepCount] real(64);
        for i in 0..<warm {
            if i < firstStepCount {
                Bridge.cudaSync();
                var firstStepWatch = new stopwatch(); firstStepWatch.start();
                stepOnce();
                Bridge.cudaSync();
                firstStepWatch.stop();
                firstSteps[i] = firstStepWatch.elapsed() * 1.0e6;
            } else {
                stepOnce();
            }
        }
        Bridge.cudaSync();
        var graph: owned Bridge.CudaGraph? = nil;
        if Graphs {
            graph = new owned Bridge.CudaGraph();
            // several ranks capturing at once in one process: thread-local mode, so
            // one rank's capture does not invalidate the others' syncs and allocations
            if Launch == "threads" && pg.worldSize > 1 then graph!.captureBeginThreadLocal();
            else graph!.captureBegin();
            stepOnce(); graph!.captureEnd();
            Bridge.cudaSync();
        }
        pg.barrier();
        var times: [0..#NumIters] real(64);
        if ProfileRange && (Launch == "procs" || pg.rank == 0) then Bridge.bridgeCudaProfilerStart();
        for i in 0..#NumIters {
            Bridge.cudaSync();
            var sw = new stopwatch(); sw.start();
            if Graphs then graph!.replay(); else stepOnce();
            Bridge.cudaSync();
            sw.stop();
            times[i] = sw.elapsed() * 1.0e6;
        }
        if ProfileRange && (Launch == "procs" || pg.rank == 0) then Bridge.bridgeCudaProfilerStop();
        for i in 0..#NumIters do times[i] = pg.allReduceMax(times[i]);   // slowest rank
        for i in 0..<firstStepCount do firstSteps[i] = pg.allReduceMax(firstSteps[i]);
        // collective: every rank reports its allocator peaks, the maximum is kept
        var peakAllocatedMiB, peakReservedMiB: int;
        Bridge.cudaMemStatsMB(peakAllocatedMiB, peakReservedMiB);
        const maxPeakAllocatedMiB = pg.allReduceMax(peakAllocatedMiB: real(64));
        const maxPeakReservedMiB = pg.allReduceMax(peakReservedMiB: real(64));
        if pg.rank == 0 {
            if StepCsvOut != "" {
                var stepLines = new list(string);
                stepLines.pushBack("step,step_us");
                for i in 0..#NumIters do stepLines.pushBack(i: string + "," + times[i]: string);
                writeLines(StepCsvOut, stepLines);
            }
            sort(times);
            if CsvOut != "" {
                var parameterCount = 0;
                for parameter in params do parameterCount += bridgeTensorNumel(parameter);
                var ncclVersion, cudnnVersion, cudartVersion: string;
                for field in distLibraryVersions().split(";") {
                    const (key, _, value) = field.partition("=");
                    select key {
                        when "nccl" do ncclVersion = value;
                        when "cudnn" do cudnnVersion = value;
                        when "cudart" do cudartVersion = value;
                    }
                }
                var tf32Matmul, tf32Cudnn, libtorchThreads: string;
                for field in distRuntimeSettings().split(";") {
                    const (key, _, value) = field.partition("=");
                    select key {
                        when "tf32_matmul" do tf32Matmul = value;
                        when "tf32_cudnn" do tf32Cudnn = value;
                        when "libtorch_threads" do libtorchThreads = value;
                    }
                }
                const medianStep = quantile(times, 0.5);
                const meanStep = (+ reduce times) / NumIters;
                var squaredDeviations = 0.0;
                for t in times do squaredDeviations += (t - meanStep) ** 2;
                const effectiveBucketCapMB = if BucketCapMB <= 0.0 then 25.0 else BucketCapMB;
                var columns = new list((string, string));
                columns.pushBack(("program", "chai"));
                columns.pushBack(("engine", Engine));
                columns.pushBack(("launch", Launch));
                columns.pushBack(("mode", if Graphs then "graphs" else "eager"));
                columns.pushBack(("compile_mode", ""));
                columns.pushBack(("model", Model));
                columns.pushBack(("world_size", pg.worldSize: string));
                columns.pushBack(("per_gpu_batch", Batch: string));
                columns.pushBack(("seq_len", if isSeq then SeqLen: string else ""));
                columns.pushBack(("precision", "fp32"));
                columns.pushBack(("strategy", "ddp"));
                columns.pushBack(("channels_last", ChannelsLast: int: string));
                columns.pushBack(("fuse_ops", FuseOps: int: string));
                columns.pushBack(("adam_mode", AdamMode));
                columns.pushBack(("bucket_cap_mb", effectiveBucketCapMB: string));
                columns.pushBack(("static_graph", ""));
                columns.pushBack(("grad_as_bucket_view", ""));
                columns.pushBack(("warmup", warm: string));
                columns.pushBack(("iters", NumIters: string));
                columns.pushBack(("seed", Seed: string));
                columns.pushBack(("param_count", parameterCount: string));
                columns.pushBack(("param_tensors", params.size: string));
                columns.pushBack(("buckets", ddp.numBuckets(): string));
                columns.pushBack(("step_us_median", medianStep: string));
                columns.pushBack(("step_us_p25", quantile(times, 0.25): string));
                columns.pushBack(("step_us_p75", quantile(times, 0.75): string));
                columns.pushBack(("step_us_min", times[0]: string));
                columns.pushBack(("step_us_max", times[NumIters - 1]: string));
                columns.pushBack(("step_us_mean", meanStep: string));
                columns.pushBack(("step_us_std", sqrt(squaredDeviations / NumIters): string));
                columns.pushBack(("throughput_global", (pg.worldSize * units * 1.0e6 / medianStep): string));
                columns.pushBack(("throughput_per_gpu", (units * 1.0e6 / medianStep): string));
                columns.pushBack(("throughput_unit", unitLabel));
                columns.pushBack(("peak_allocated_mib", maxPeakAllocatedMiB: int: string));
                columns.pushBack(("peak_reserved_mib", maxPeakReservedMiB: int: string));
                columns.pushBack(("libtorch_version", ""));
                columns.pushBack(("libtorch_git", ""));
                columns.pushBack(("nccl_version", ncclVersion));
                columns.pushBack(("cudnn_version", cudnnVersion));
                columns.pushBack(("cuda_runtime_version", cudartVersion));
                columns.pushBack(("libtorch_cuda_path", mappedLibraryPath("/libtorch_cuda.so")));
                columns.pushBack(("tf32_matmul", tf32Matmul));
                columns.pushBack(("tf32_cudnn", tf32Cudnn));
                columns.pushBack(("chapel_threads", here.maxTaskPar: string));
                columns.pushBack(("libtorch_threads", libtorchThreads));
                for i in 0..<firstStepCount do
                    columns.pushBack(("first_step_us_" + (i + 1): string, if i < warm then firstSteps[i]: string else ""));
                columns.pushBack(("loss_csv_path", LossCsvOut));
                var header, row: string;
                var firstColumn = true;
                for (name, value) in columns {
                    if !firstColumn { header += ","; row += ","; }
                    header += name;
                    row += value;
                    firstColumn = false;
                }
                var csvLines = new list(string);
                csvLines.pushBack(header);
                csvLines.pushBack(row);
                writeLines(CsvOut, csvLines);
            }
            const n = NumIters;
            const mn = (+ reduce times) / n;
            var sq = 0.0; for t in times do sq += (t - mn) ** 2;
            writeln("ddp world=", pg.worldSize, " engine=", Engine, " launch=", Launch, " mode=", if Graphs then "chai-graphs" else "eager",
                    " per_gpu_batch=", Batch, " channels_last=", ChannelsLast: int,
                    " fuse_ops=", FuseOps: int, " param_tensors=", params.size,
                    " buckets=", ddp.numBuckets());
            writeln(Model, " ddp training step mean=", fmt(mn), " us  std=", fmt(sqrt(sq / n)),
                    " us  p50=", fmt(times[n / 2]), " us");
            writeln(Model, " ddp throughput: train=", fmt(pg.worldSize * units * 1.0e6 / mn), " ",
                    unitLabel, "  per_gpu=", fmt(units * 1.0e6 / mn), " ", unitLabel);
        }
    }

    // call once per process, before its rank tasks start: libtorch's seed call reseeds the generators of every GPU
    proc seedProcess() {
        if Seed >= 0 then Bridge.bridgeManualSeed(Seed);
    }

    proc runRank(pg) {
        select Model {
            when "resnet50"  { var m = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=true); runRankModel(pg, m, false); }
            when "alexnet"   { var m = new AlexNet(numClasses=NumClasses, adaptivePoolSize=AlexPool, dropoutP=0.0, training=true); runRankModel(pg, m, false); }
            when "vgg11"     { var m = new VGG("vgg11", NumClasses, VggPool, 0.0, VggBN, true); runRankModel(pg, m, false); }
            when "vgg16"     { var m = new VGG("vgg16", NumClasses, VggPool, 0.0, VggBN, true); runRankModel(pg, m, false); }
            when "vgg19"     { var m = new VGG("vgg19", NumClasses, VggPool, 0.0, VggBN, true); runRankModel(pg, m, false); }
            when "resnet18"  { var m = new ResNetBasic(2,2,2,2,NumClasses,Cifar,true); runRankModel(pg, m, false); }
            when "resnet34"  { var m = new ResNetBasic(3,4,6,3,NumClasses,Cifar,true); runRankModel(pg, m, false); }
            when "resnet101" { var m = new ResNetBottleneck(3,4,23,3,NumClasses,Cifar,true); runRankModel(pg, m, false); }
            when "resnet152" { var m = new ResNetBottleneck(3,8,36,3,NumClasses,Cifar,true); runRankModel(pg, m, false); }
            when "densenet121" { var m = new DenseNet121(NumClasses, Cifar, true); runRankModel(pg, m, false); }
            when "squeezenet"  { var m = new SqueezeNet(NumClasses, Cifar, 0.0, true); runRankModel(pg, m, false); }
            when "googlenet"   { var m = new GoogLeNet(NumClasses, Cifar, 0.0, true); runRankModel(pg, m, false); }
            when "nin"         { var m = new NiN(NumClasses, Cifar, 0.0, true); runRankModel(pg, m, false); }
            when "mlp"         { var m = new MLP(3 * ImgH * ImgW, 512, NumClasses, true); runRankModel(pg, m, false); }
            when "vit"         { var m = new ViT(ImgH, 4, 3, EmbDim, NHead, NumLayers, DimFf, NumClasses, true); runRankModel(pg, m, false); }
            when "mlpmixer"    { var m = new MLPMixer(ImgH, 4, 3, EmbDim, NumLayers, 128, DimFf, NumClasses, true); runRankModel(pg, m, false); }
            when "gpt"  { var m = new BridgeGPT(vocabSize=Vocab, dModel=EmbDim, nHead=NHead, numLayers=NumLayers, dimFf=DimFf, maxLen=MaxLen, dropoutP=0.0, training=true); runRankModel(pg, m, true); }
            when "bert" { var m = new BERT(Vocab, EmbDim, NHead, NumLayers, DimFf, MaxLen, 0.0, true); runRankModel(pg, m, true); }
            otherwise do halt("unknown Model: " + Model);
        }
    }
}
