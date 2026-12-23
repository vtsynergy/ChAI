#!/usr/bin/env python3
"""PyTorch microbenchmarks, with the same shapes as benchmarks/chai/bench_microops.chpl.

Each timing wraps a direct (non-lambda) call to the op. The loop structure matches
the Chapel version, so each side pays one timer start and stop per timed op
(`perf_counter()` here, `stopwatch` there).
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F


def report(name, times_us):
    times_us.sort()
    mean = statistics.mean(times_us)
    std = statistics.stdev(times_us)
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(
        f"{name:<40} mean={mean:9.2f} us  std={std:9.2f} us  "
        f"p50={p50:9.2f} us  p95={p95:9.2f} us"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    print(f"PyTorch microbenchmarks (device={dev})")
    print(f"warmup={args.warmup} timed={args.iters}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    W, I = args.warmup, args.iters

    def time_op(label, op_fn):
        # Warm up and time op_fn(), syncing around each timed call so GPU timings
        # include kernel completion, not only the launch.
        for _ in range(W):
            op_fn()
        _sync()
        ts = []
        for _ in range(I):
            _sync()
            t0 = time.perf_counter()
            op_fn()
            _sync()
            t1 = time.perf_counter()
            ts.append((t1 - t0) * 1e6)
        report(label, ts)

    # matmul
    for N in [64, 256, 1024]:
        a = torch.randn(N, N, device=dev)
        b = torch.randn(N, N, device=dev)
        time_op(f"matmul[{N}x{N}]", lambda a=a, b=b: torch.matmul(a, b))

    # conv2d
    x = torch.randn(1, 3, 64, 64, device=dev)
    w = torch.randn(16, 3, 3, 3, device=dev)
    b = torch.randn(16, device=dev)
    time_op("conv2d[1x3x64x64,k=3,oc=16]",
            lambda: F.conv2d(x, w, b, stride=1, padding=1))

    x = torch.randn(1, 64, 32, 32, device=dev)
    w = torch.randn(128, 64, 3, 3, device=dev)
    b = torch.randn(128, device=dev)
    time_op("conv2d[1x64x32x32,k=3,oc=128]",
            lambda: F.conv2d(x, w, b, stride=1, padding=1))

    # layer_norm
    x = torch.randn(4, 32, 128, device=dev)
    w = torch.ones(128, device=dev)
    b = torch.zeros(128, device=dev)
    time_op("layer_norm[4x32x128, last_dim=128]",
            lambda: F.layer_norm(x, [128], w, b, 1e-5))

    # softmax
    x = torch.randn(4, 32, 128, device=dev)
    time_op("softmax[4x32x128, dim=-1]",
            lambda: F.softmax(x, dim=2))

    # SDPA
    q = torch.randn(4, 8, 32, 64, device=dev)
    k = torch.randn(4, 8, 32, 64, device=dev)
    v = torch.randn(4, 8, 32, 64, device=dev)
    time_op("sdpa[B=4,H=8,L=32,D=64]",
            lambda: F.scaled_dot_product_attention(q, k, v))

    # relu / gelu
    x = torch.randn(1024, 1024, device=dev)
    time_op("relu[1024x1024]", lambda: F.relu(x))
    time_op("gelu[1024x1024]", lambda: F.gelu(x))

    # linear
    x = torch.randn(4, 32, 128, device=dev)
    w = torch.randn(512, 128, device=dev)
    b = torch.randn(512, device=dev)
    time_op("linear[4x32x128 -> 512]",
            lambda: F.linear(x, w, b))

    print()
    print("done")


if __name__ == "__main__":
    main()
