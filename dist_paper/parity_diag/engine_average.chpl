// Checks that the gradient average of ChAI's own DDP engine is correct to rounding, on vision models.
// Trains as chai-native does in the loss test. At every step it copies each rank's own gradients before the all-reduces,
// sends all of them to every rank, and checks every element of the engine's average. Adding N floats in any order and
// dividing by N, a power of 2, errs by at most gamma(N-1) x the sum of their absolute values / N; anything larger is a bug.
// -sAverage=engine trains with the engine's average. The others train with an average computed here from the same gradients:
// exact (float64, then rounded), forward and reverse (float32, in rank order or the opposite), pairs (float32, two by two).
use BenchDdp;
use Bridge;
use BridgeDist;
use CTypes;
use IO;
use List;
use Math;

enum averageKind { engine, exact, forward, reverse, pairs }
config const Average = averageKind.engine;
config const OutCsv = "";

proc averageOf(const ref gradients, i: int, worldSize: int): real(32) {
    var total: real(32) = 0.0: real(32);
    select Average {
        when averageKind.forward do for r in 0..<worldSize do total += gradients[r][i];
        when averageKind.reverse do for r in 0..<worldSize by -1 do total += gradients[r][i];
        when averageKind.pairs do for r in 0..<worldSize by 2 do total += gradients[r][i] + gradients[r + 1][i];
        otherwise {
            var exactTotal = 0.0;
            for r in 0..<worldSize do exactTotal += gradients[r][i]: real;
            return (exactTotal / worldSize): real(32);
        }
    }
    return total / (worldSize: real(32));
}

// written so that a NaN counts as beyond rounding
proc beyondRounding(const ref gradients, average: real(32), i: int, worldSize: int): bool {
    const unitRoundoff = 2.0 ** (-24);
    const gamma = (worldSize - 1) * unitRoundoff / (1.0 - (worldSize - 1) * unitRoundoff);
    const underflow = worldSize * 2.0 ** (-126);
    var total, magnitude = 0.0;
    for r in 0..<worldSize {
        total += gradients[r][i]: real;
        magnitude += abs(gradients[r][i]: real);
    }
    return !(abs(average: real * worldSize - total) <= gamma * magnitude + underflow);
}

proc trainAndCheck(comm: borrowed NcclComm, ref model) {
    const worldSize = comm.worldSize;
    var input = visionInputFromFile();
    var target = randLabels(Batch, NumClasses, comm.rank);
    var params = collectParamsArray(model), buffers = collectBuffersIfAny(model);
    loadTensors(params, "params.txt");
    if buffers.size > 0 then loadTensors(buffers, "buffers.txt");
    const manifest = readManifest(InitDir + "/params.txt");
    var ddp = newDDP(comm, params, buffers, bucketCapMB=BucketCapMB, broadcastBuffers=BroadcastBuffers, captureReady=false);
    var optimizer = makeOptimizer(params, 1.0e-3);

    const parameterCount = params.size;
    var offsets: [0..parameterCount] int;
    for p in 0..<parameterCount do offsets[p + 1] = offsets[p] + bridgeTensorNumel(params[p]);
    const elementCount = offsets[parameterCount];
    var gradients: [0..<worldSize] [0..<elementCount] real(32);
    var engineAverage, ownAverage: [0..<elementCount] real(32);
    var lines = new list(string);
    lines.pushBack("average,step,loss_mean,loss_rank0,elements,beyond_rounding,not_nearest,relative_error,rank_difference");

    for step in 0..<LossSteps {
        optimizer.zeroGrad();
        ddp.preForward();
        var output = model.forward(input.borrow(), Batch);
        ddp.postForward();
        var loss = crossEntropyLoss(output.borrow(), target.borrow());
        // NativeDDP.backward, with a pause before its all-reduces to copy this rank's own gradients
        bridgeNativeDdpArm(ddp.h);
        loss.backward();
        var ownGradients = new BridgeTensor(bridgeGradsFlat(tensorsPtr(params), parameterCount: c_int));
        Bridge.cudaSync();
        for bucket in 0..<ddp.numBuckets() do bridgeNativeDdpReduceBucket(ddp.h, bucket);
        bridgeNativeDdpFinish(ddp.h);
        var averaged = new BridgeTensor(bridgeGradsFlat(tensorsPtr(params), parameterCount: c_int));
        Bridge.cudaSync();
        const lossValue = loss.item(): real;
        const meanLoss = comm.allReduceSum(lossValue) / worldSize;

        for root in 0..<worldSize {
            var handles: [0..0] bridge_tensor_t;
            handles[0] = bridgeClone(ownGradients.handle);
            comm.broadcast(handles, root);
            bridgeTensorCopyOut(handles[0], c_ptrTo(gradients[root][0]));
            freeBridgeTensorHandle(handles[0]);
        }
        bridgeTensorCopyOut(averaged.handle, c_ptrTo(engineAverage[0]));
        var rankZero: [0..0] bridge_tensor_t;
        rankZero[0] = bridgeClone(averaged.handle);
        comm.broadcast(rankZero, 0);
        const rankDifference = comm.allReduceMax(bridgeRelDiff(averaged.handle, rankZero[0]));
        freeBridgeTensorHandle(rankZero[0]);

        var beyond, notNearest = 0;
        var squaredError, squaredNorm = 0.0;
        forall i in 0..<elementCount with (+ reduce beyond, + reduce notNearest, + reduce squaredError, + reduce squaredNorm) {
            var total = 0.0;
            for r in 0..<worldSize do total += gradients[r][i]: real;
            const exact = total / worldSize;
            if beyondRounding(gradients, engineAverage[i], i, worldSize) then beyond += 1;
            if engineAverage[i] != exact: real(32) then notNearest += 1;
            squaredError += (engineAverage[i]: real - exact) ** 2;
            squaredNorm += exact ** 2;
        }
        if comm.rank == 0 {
            const relativeError = sqrt(squaredError / squaredNorm);
            writeln("AVERAGE ", Average, " step ", step, ": loss ", meanLoss, ", ", beyond, " of ", elementCount,
                    " elements beyond rounding, ", notNearest, " not the nearest float, relative error ", relativeError);
            if beyond > 0 then
                for p in 0..<parameterCount {
                    var count = 0;
                    for i in offsets[p]..<offsets[p + 1] do if beyondRounding(gradients, engineAverage[i], i, worldSize) then count += 1;
                    if count > 0 then writeln("  BEYOND ", manifest[p].name, ": ", count, " of ", offsets[p + 1] - offsets[p]);
                }
            const lossText = try! "%.9er,%.9er".format(meanLoss, lossValue);
            const errorText = try! "%.6er,%.6er".format(relativeError, rankDifference);
            lines.pushBack(Average: string + "," + step: string + "," + lossText + "," + elementCount: string + "," +
                           beyond: string + "," + notNearest: string + "," + errorText);
        }

        if Average != averageKind.engine {
            forall i in 0..<elementCount do ownAverage[i] = averageOf(gradients, i, worldSize);
            for p in 0..<parameterCount {
                const dimensions = bridgeTensorDim(params[p]): int;
                var sizes: [0..<dimensions] uint(32);
                bridgeTensorSizes(params[p], c_ptrTo(sizes[0]));
                var values = new BridgeTensor(bridgeFromBlobCopy(c_ptrTo(ownAverage[offsets[p]]), c_ptrTo(sizes[0]),
                                                                 dimensions: uint(32), false));
                var gradient = new BridgeTensor(bridgeGetGrad(params[p]));
                bridgeCopyInto(gradient.handle, values.handle);
            }
        }
        optimizer.step();
    }
    if comm.rank == 0 {
        writeLines(OutCsv, lines);
        writeln("ENGINE AVERAGE DONE ", Model, " average=", Average, " ranks=", worldSize, " FuseOps=", FuseOps,
                " ChannelsLast=", ChannelsLast);
    }
}

proc main() {
    Bridge.useGPU();
    seedProcess();
    const (isProcess, launch) = procLaunch();
    if !isProcess then halt("start it with torchrun");
    if launch.worldSize != 2 ** log2(launch.worldSize) then halt("the number of ranks must be a power of 2");
    var store = procStore(launch);
    var comm = new NcclComm(store.borrow(), launch.rank, launch.worldSize, device=launch.localRank);
    select Model {
        when "resnet50" { var m = new ResNet50(numClasses=NumClasses, cifar=Cifar, training=true); trainAndCheck(comm.borrow(), m); }
        otherwise do halt("unknown Model: " + Model);
    }
    comm.barrier();
}
