// GPU smoke test
//
// Exercises the multi-GPU-extensible device API end-to-end:
// - numCudaDevices reports >0 on a CUDA libtorch build
// - useGPU(0) sets the default device to CUDA:0
// - tensors created via bridge_zeros/randn/from_blob_copy land on GPU
// - tensor_to_device round-trips CPU <-> GPU and reports correct device IDs
// - cudaSync executes (no-op on CPU, real sync on GPU)
// - a tiny transformer encoder forward+backward runs entirely on GPU
//
// Pass criterion: every assertion below holds, training loss drops by at
// least 50% over NumEpochs, and the program exits cleanly.

use Tensor;
use CTypes;
use Math;
use BridgeLayers;

config const NumEpochs = 30;
config const B = 2;
config const L = 4;
config const dModel = 8;
config const nHead = 2;
config const dimFf = 16;
config const DeviceIdx = 0;

proc btFromData(const ref data: [] real(32), shape: ?dim*int,
                requiresGrad: bool = false): owned BridgeTensor {
    var sizes: [0..<dim] uint(32);
    for i in 0..<dim do sizes[i] = shape(i): uint(32);
    return new BridgeTensor(Bridge.bridgeFromBlobCopy(
        c_ptrToConst(data): c_ptr(real(32)),
        c_ptrTo(sizes),
        dim: uint(32),
        requiresGrad));
}

proc main() {
    writeln("GPU smoke test");
    type f = real(32);

    // 1. Device introspection
    const nCuda = Bridge.numCudaDevices();
    writeln("numCudaDevices = ", nCuda);
    if nCuda == 0 {
        writeln("FAIL: no CUDA devices visible (libtorch built without CUDA, or no GPU on this node).");
        exit(1);
    }
    writeln("defaultDeviceId before useGPU = ", Bridge.defaultDeviceId(), "  (0=CPU)");

    // 2. Switch to GPU
    Bridge.useGPU(DeviceIdx);
    if !Bridge.onGPU() {
        writeln("FAIL: useGPU did not flip default device to CUDA");
        exit(1);
    }
    writeln("defaultDeviceId after useGPU(", DeviceIdx, ") = ",
            Bridge.defaultDeviceId(), "  (1=CUDA:0)");

    // 3. bridge_zeros lands on GPU
    var zSize: [0..<2] uint(32) = [4: uint(32), 8: uint(32)];
    var zHandle = Bridge.bridgeZeros(c_ptrTo(zSize), 2: uint(32), false);
    const zDev = Bridge.tensorDeviceId(zHandle);
    writeln("bridge_zeros device id = ", zDev, "  expect 1 (CUDA:0)");
    if zDev != 1 { writeln("FAIL: zeros not on GPU"); exit(1); }
    Bridge.freeBridgeTensor(zHandle);

    // 4. Per-tensor migration GPU -> CPU -> GPU
    var hShape: [0..<2] uint(32) = [4: uint(32), 8: uint(32)];
    var hOnGpu = Bridge.bridgeRandn(c_ptrTo(hShape), 2: uint(32), false);
    writeln("randn initial device = ", Bridge.tensorDeviceId(hOnGpu), " (expect 1)");

    var hOnCpu = Bridge.tensorToDevice(hOnGpu, 0);
    writeln("after toDevice(0)    = ", Bridge.tensorDeviceId(hOnCpu), " (expect 0)");
    if Bridge.tensorDeviceId(hOnCpu) != 0 { writeln("FAIL"); exit(1); }

    var hBackOnGpu = Bridge.tensorToDevice(hOnCpu, 1);
    writeln("after toDevice(1)    = ", Bridge.tensorDeviceId(hBackOnGpu), " (expect 1)");
    if Bridge.tensorDeviceId(hBackOnGpu) != 1 { writeln("FAIL"); exit(1); }

    Bridge.freeBridgeTensor(hOnGpu);
    Bridge.freeBridgeTensor(hOnCpu);
    Bridge.freeBridgeTensor(hBackOnGpu);

    // 5. cudaSync: a no-op on CPU, a real sync on GPU
    Bridge.cudaSync();
    writeln("cudaSync() returned cleanly");

    // 6. Tiny transformer encoder forward+backward on GPU
    writeln("");
    writeln("TransformerEncoderLayer training on GPU (B=", B,
            " L=", L, " dModel=", dModel, " nHead=", nHead,
            " dimFf=", dimFf, ")");

    var encoderLayer = new BridgeTransformerEncoderLayer(
        dModel=dModel, nHead=nHead, dimFf=dimFf, dropoutP=0.0, training=true);

    var xData: [0..#(B * L * dModel)] f;
    for i in 0..#xData.size do xData[i] = ((i % 5) - 2): f * 0.1: f;
    var x = btFromData(xData, (B, L, dModel));

    var targetData: [0..#(B * L * dModel)] f;
    for i in 0..#targetData.size do targetData[i] = sin((i: f) * 0.1: f);
    var target = btFromData(targetData, (B, L, dModel));

    writeln("input  device = ", Bridge.tensorDeviceId(x.handle), " (expect 1)");
    writeln("target device = ", Bridge.tensorDeviceId(target.handle), " (expect 1)");

    var params = collectParamsArray(encoderLayer);
    writeln("encoder has ", params.size, " parameter tensors");
    for p in params {
        if Bridge.tensorDeviceId(p) != 1 {
            writeln("FAIL: parameter not on GPU");
            exit(1);
        }
    }

    var opt = new Adam(params, lr=1e-2);

    var initialLoss: f;
    var finalLoss: f;
    for epoch in 1..NumEpochs {
        opt.zeroGrad();
        var output = encoderLayer.forward(x.borrow(), B, L);
        var loss = mseLoss(output.borrow(), target.borrow());
        loss.backward();
        opt.step();
        const lossVal = loss.item();
        if epoch == 1 then initialLoss = lossVal;
        if epoch == NumEpochs then finalLoss = lossVal;
        if epoch == 1 || epoch % 5 == 0 || epoch == NumEpochs then
            writeln("epoch ", epoch, "  loss = ", lossVal);
    }
    Bridge.cudaSync();

    writeln("");
    writeln("Initial loss: ", initialLoss, "   Final loss: ", finalLoss);
    if finalLoss < initialLoss * 0.5: f {
        writeln("GPU training PASSED (final < 50% of initial)");
    } else {
        writeln("FAIL: loss did not drop by 50%+");
        exit(1);
    }
    writeln("GPU smoke test complete");
}
