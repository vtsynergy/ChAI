#!/usr/bin/env python3
import argparse
import math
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
    print(f"{name:<40} mean={mean:9.2f} us  std={std:9.2f} us  p50={p50:9.2f} us  p95={p95:9.2f} us")


def init_linear(out_f, in_f, device):
    """Uniform weight with bound sqrt(5) * sqrt(3 / in_f), as ChAI's BridgeLinear init
    does, and uniform bias with bound 1 / sqrt(in_f)."""
    bound_w = math.sqrt(5.0) * math.sqrt(3.0 / in_f)
    w = torch.empty(out_f, in_f, device=device).uniform_(-bound_w, bound_w)
    bound_b = 1.0 / math.sqrt(in_f)
    b = torch.empty(out_f, device=device).uniform_(-bound_b, bound_b)
    w.requires_grad_(True)
    b.requires_grad_(True)
    return w, b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d-in", type=int, default=128)
    p.add_argument("--h", type=int, default=256)
    p.add_argument("--d-out", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    print("PyTorch MLP training benchmark (bare libtorch, no nn.Module)")
    print(f"D_in={args.d_in} H={args.h} D_out={args.d_out} B={args.batch}")
    print(f"warmup={args.warmup} timed={args.iters}")
    print(f"device={dev}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    w1, b1 = init_linear(args.h, args.d_in, dev)
    w2, b2 = init_linear(args.d_out, args.h, dev)
    params = [w1, b1, w2, b2]

    x = torch.randn(args.batch, args.d_in, device=dev)
    y = torch.randn(args.batch, args.d_out, device=dev)

    opt = torch.optim.Adam(params, lr=1e-3)

    # Forward only
    for _ in range(args.warmup):
        F.linear(F.relu(F.linear(x, w1, b1)), w2, b2)
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        F.linear(F.relu(F.linear(x, w1, b1)), w2, b2)
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("MLP forward only", ts)

    # Full training step
    for _ in range(args.warmup):
        opt.zero_grad()
        pred = F.linear(F.relu(F.linear(x, w1, b1)), w2, b2)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        pred = F.linear(F.relu(F.linear(x, w1, b1)), w2, b2)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("MLP training step (fwd+bwd+Adam)", ts)


if __name__ == "__main__":
    main()
