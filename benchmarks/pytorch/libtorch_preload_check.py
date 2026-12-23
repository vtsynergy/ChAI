"""Which libtorch, CUDA and NCCL libraries a PyTorch process maps.

    LD_PRELOAD=<ChAI's libc10, libc10_cuda, libtorch_cpu, libtorch_cuda, libtorch> \
        torchrun --standalone --nproc-per-node=2 libtorch_preload_check.py --expect chai
    torchrun --standalone --nproc-per-node=2 libtorch_preload_check.py --expect wheel

Each rank runs one NCCL all-reduce, one cuDNN convolution forward and backward and one cuBLAS matmul, so the
libraries they need are loaded. Rank 0 then lists every mapped library of interest with the tree it came from,
the runtime cuBLAS version of each mapped cuBLAS, and the NCCL and cuDNN versions. After that list is taken it
also loads both cuBLAS builds by path (ChAI's bundled copy and the wheel's nvidia-cublas package, RTLD_LOCAL) and
records both versions, whichever one the process uses. --csv-out appends every line as a CSV row. Exit status 1
if any of the five preloadable libtorch libraries is mapped from the other tree.
"""

import argparse
import csv
import ctypes
import os
import re
from pathlib import Path

import torch
import torch.distributed as dist

WHEEL_LIBRARY_DIRECTORY = Path(torch.__file__).resolve().parent / "lib"
SITE_PACKAGES = Path(torch.__file__).resolve().parent.parent
CHAI_LIBRARY_DIRECTORY = Path(__file__).resolve().parents[2] / "libtorch_cuda" / "lib"
PRELOADABLE = ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"]
LIBRARY_PATTERN = re.compile(r"/lib(torch|c10|nccl|cudnn|cublas|cudart|cufft|curand|cusparse|nvrtc|nvToolsExt|gomp)"
                             r"[^/]*\.so[^/]*$")


def mapped_libraries():
    paths = set()
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            if len(fields) >= 6 and LIBRARY_PATTERN.search(fields[5]):
                paths.add(str(Path(fields[5]).resolve()))
    return sorted(paths)


def tree_of(path):
    if path.startswith(str(CHAI_LIBRARY_DIRECTORY)):
        return "chai"
    if path.startswith(str(WHEEL_LIBRARY_DIRECTORY)):
        return "wheel"
    if path.startswith(str(SITE_PACKAGES / "nvidia")):
        return "nvidia-package"
    return "other"


def cublas_version(path):
    library = ctypes.CDLL(path)
    parts = []
    # cublasGetProperty: 0 major, 1 minor, 2 patch level; no handle needed
    for property_index in range(3):
        value = ctypes.c_int()
        if library.cublasGetProperty(property_index, ctypes.byref(value)) != 0:
            return "unknown"
        parts.append(str(value.value))
    return ".".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expect", required=True, choices=["chai", "wheel"])
    parser.add_argument("--csv-out", default="")
    arguments = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    reduced = torch.ones(1024, device=device)
    dist.all_reduce(reduced)
    convolution = torch.nn.Conv2d(3, 16, 3).to(device)
    images = torch.randn(8, 3, 32, 32, device=device, requires_grad=True)
    convolution(images).sum().backward()
    product = torch.randn(256, 256, device=device) @ torch.randn(256, 256, device=device)
    torch.cuda.synchronize()
    world = dist.get_world_size()
    expected_sum = float(world)
    reduction_ok = bool((reduced == expected_sum).all())
    del product

    if dist.get_rank() == 0:
        records = []
        print(f"PRELOAD CHECK expect={arguments.expect} LD_PRELOAD={os.environ.get('LD_PRELOAD', '')}")
        print(f"torch {torch.__version__} git {torch.version.git_version} nccl {torch.cuda.nccl.version()} "
              f"cudnn {torch.backends.cudnn.version()} all_reduce_ok={int(reduction_ok)} world={world}")
        records += [("version", "", "torch", torch.__version__), ("version", "", "nccl", str(torch.cuda.nccl.version())),
                    ("version", "", "cudnn", str(torch.backends.cudnn.version()))]
        paths = mapped_libraries()
        for path in paths:
            line = f"MAPPED {tree_of(path):14s} {path}"
            version = ""
            if re.search(r"/libcublas(-[0-9a-f]+)?\.so", path):
                version = cublas_version(path)
                line += f"  cuBLAS {version}"
            print(line)
            records.append(("mapped", tree_of(path), path, version))
        # both cuBLAS builds, loaded by path after the mapping list was taken
        cublas_builds = sorted(CHAI_LIBRARY_DIRECTORY.glob("libcublas-*.so.12")) + \
            [SITE_PACKAGES / "nvidia" / "cublas" / "lib" / "libcublas.so.12"]
        for build_path in cublas_builds:
            version = cublas_version(str(build_path)) if build_path.exists() else "missing"
            print(f"CUBLAS VERSION {tree_of(str(build_path.resolve())):14s} {build_path} {version}")
            records.append(("cublas_version", tree_of(str(build_path.resolve())), str(build_path), version))
        failures = []
        for name in PRELOADABLE:
            trees = sorted({tree_of(path) for path in paths if Path(path).name == name})
            if trees != [arguments.expect]:
                failures.append(f"{name} mapped from {trees or 'nowhere'}")
        # the same library from two places, for example ChAI's and the nvidia package's cuDNN
        basenames = {}
        for path in paths:
            stem = re.sub(r"(-[0-9a-f]{8})?\.so.*$", "", Path(path).name)
            basenames.setdefault(stem, []).append(path)
        for stem, copies in sorted(basenames.items()):
            if len(copies) > 1:
                print(f"TWO COPIES {stem}: " + " ".join(copies))
        if not reduction_ok:
            failures.append("all_reduce result wrong")
        verdict = "PASS" if not failures else "FAIL: " + "; ".join(failures)
        print("PRELOAD CHECK " + verdict, flush=True)
        records.append(("verdict", "", "", verdict))
        if arguments.csv_out:
            is_new = not Path(arguments.csv_out).exists()
            with open(arguments.csv_out, "a", newline="") as output:
                writer = csv.writer(output)
                if is_new:
                    writer.writerow(["job_id", "expect", "ld_preload", "kind", "tree", "path_or_name", "value"])
                for kind, tree, name, value in records:
                    writer.writerow([os.environ.get("SLURM_JOB_ID", ""), arguments.expect,
                                     os.environ.get("LD_PRELOAD", ""), kind, tree, name, value])
        exit_code = 1 if failures else 0
    else:
        exit_code = 0
    dist.destroy_process_group()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
