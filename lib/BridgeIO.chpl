// Weight / data I/O for shared-weight loss-parity and checkpoint loading.
// Uses a raw little-endian float32 .bin format
// with shapes recorded in the manifests, written by parity_pytorch.py:
//   params.txt / buffers.txt : "name d0 d1 ..." per line (collectParams order).
//   <name>.bin : raw <f4 C-order. input.bin/input.shape, target.bin/target.shape.

module BridgeIO {
    public use Bridge;
    public use BridgeLayers;
    use CTypes;
    use List;
    use IO;

    proc _prod(const ref dims: [] int): int {
        var p = 1;
        for d in dims do p *= d;
        return p;
    }

    proc readRawF32(path: string, n: int): [0..#n] real(32) {
        var buf: [0..#n] real(32);
        var f = try! open(path, ioMode.r);
        var r = try! f.reader(locking=false, deserializer=new binaryDeserializer(endianness.little));
        try! r.readBinary(buf);
        return buf;
    }

    // Load a raw float32 .bin with given dims into a libtorch-owned BridgeTensor.
    proc loadTensorBin(path: string, const ref dims: [] int, requiresGrad: bool): owned BridgeTensor {
        const n = _prod(dims);
        var buf = readRawF32(path, n);
        var sizes: [0..#dims.size] uint(32);
        for i in 0..#dims.size do sizes[i] = dims[i]: uint(32);
        return new BridgeTensor(bridgeFromBlobCopy(
            c_ptrToConst(buf): c_ptr(real(32)), c_ptrTo(sizes), dims.size: uint(32), requiresGrad));
    }

    // Load a raw float32 .bin, cast to int64 (for embedding indices / CE targets).
    proc loadInt64Bin(path: string, const ref dims: [] int): owned BridgeTensor {
        const n = _prod(dims);
        var fbuf = readRawF32(path, n);
        var ibuf: [0..#n] int(64);
        for i in 0..#n do ibuf[i] = fbuf[i]: int(64);
        var sizes: [0..#dims.size] uint(32);
        for i in 0..#dims.size do sizes[i] = dims[i]: uint(32);
        return new BridgeTensor(bridgeFromBlobInt64(
            c_ptrToConst(ibuf): c_ptr(int(64)), c_ptrTo(sizes), dims.size: uint(32)));
    }

    proc readShapeFile(path: string): [] int {
        var f = try! open(path, ioMode.r);
        var r = try! f.reader(locking=false);
        const s = try! r.readAll(string);
        var lst = new list(int);
        for tok in s.split(" ") do
            if tok.strip().size > 0 then lst.pushBack(try! (tok.strip(): int));
        var arr: [0..#lst.size] int;
        for i in 0..#lst.size do arr[i] = lst[i];
        return arr;
    }

    // Returns a list of (name, dims) parsed from a manifest ("name d0 d1 ...").
    record NameShape { var name: string; var dims: list(int); }

    proc readManifest(path: string): list(NameShape) {
        var result = new list(NameShape);
        var f = try! open(path, ioMode.r);
        var r = try! f.reader(locking=false);
        const content = try! r.readAll(string);
        for line in content.split("\n") {
            const ln = line.strip();
            if ln.size == 0 then continue;
            var toks = ln.split(" ");
            var ns: NameShape;
            ns.name = toks[0];
            for i in 1..<toks.size do
                if toks[i].strip().size > 0 then ns.dims.pushBack(try! (toks[i].strip(): int));
            result.pushBack(ns);
        }
        return result;
    }

    proc collectBuffersArray(const ref m): [] bridge_tensor_t {
        var lst = new list(bridge_tensor_t);
        m.collectBuffers(lst);
        var arr: [0..#lst.size] bridge_tensor_t;
        for i in 0..#lst.size do arr[i] = lst[i];
        return arr;
    }

    proc loadModelParams(const ref model, dir: string) {
        var manifest = readManifest(dir + "/params.txt");
        var handles = collectParamsArray(model);
        if manifest.size != handles.size then
            halt("param count mismatch: manifest=" + manifest.size: string +
                 " model=" + handles.size: string);
        for i in 0..#manifest.size {
            const ref ns = manifest[i];
            var dimsArr: [0..#ns.dims.size] int;
            for j in 0..#ns.dims.size do dimsArr[j] = ns.dims[j];
            var t = loadTensorBin(dir + "/" + ns.name + ".bin", dimsArr, false);
            bridgeCopyInto(handles[i], t.handle);
        }
    }

    proc loadModelBuffers(const ref model, dir: string) {
        var manifest = readManifest(dir + "/buffers.txt");
        var handles = collectBuffersArray(model);
        if manifest.size != handles.size then
            halt("buffer count mismatch: manifest=" + manifest.size: string +
                 " model=" + handles.size: string);
        for i in 0..#manifest.size {
            const ref ns = manifest[i];
            var dimsArr: [0..#ns.dims.size] int;
            for j in 0..#ns.dims.size do dimsArr[j] = ns.dims[j];
            var t = loadTensorBin(dir + "/" + ns.name + ".bin", dimsArr, false);
            bridgeCopyInto(handles[i], t.handle);
        }
    }

    // Load the fixed input batch (float for vision, int64 indices for sequence).
    proc loadInputFloat(dir: string): owned BridgeTensor {
        var dims = readShapeFile(dir + "/input.shape");
        return loadTensorBin(dir + "/input.bin", dims, false);
    }
    proc loadInputInt64(dir: string): owned BridgeTensor {
        var dims = readShapeFile(dir + "/input.shape");
        return loadInt64Bin(dir + "/input.bin", dims);
    }
    proc loadTargetInt64(dir: string): owned BridgeTensor {
        var dims = readShapeFile(dir + "/target.shape");
        return loadInt64Bin(dir + "/target.bin", dims);
    }
}
