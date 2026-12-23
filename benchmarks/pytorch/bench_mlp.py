#!/usr/bin/env python3
import argparse
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, d_in, h, d_out):
        super().__init__()
        self.lin1 = nn.Linear(d_in, h)
        self.lin2 = nn.Linear(h, d_out)

    def forward(self, x):
        return self.lin2(F.relu(self.lin1(x)))


def report(name, times_us):
    times_us.sort()
    mean = statistics.mean(times_us)
    std = statistics.stdev(times_us)
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(f"{name:<40} mean={mean:9.2f} us  std={std:9.2f} us  p50={p50:9.2f} us  p95={p95:9.2f} us")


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
    # when timing GPU work, perf_counter() must wrap a sync because
    # CUDA kernels return to host before the device is done. _sync is a no-op
    # on CPU so the same code path benchmarks both modes.
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    print("PyTorch MLP training benchmark (nn.Module)")
    print(f"D_in={args.d_in} H={args.h} D_out={args.d_out} B={args.batch}")
    print(f"warmup={args.warmup} timed={args.iters}")
    print(f"device={dev}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    model = MLP(args.d_in, args.h, args.d_out).to(dev)
    x = torch.randn(args.batch, args.d_in, device=dev)
    y = torch.randn(args.batch, args.d_out, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Forward only (with grad enabled, matches ChAI behavior)
    for _ in range(args.warmup):
        model(x)
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        model(x)
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("MLP forward only", ts)

    # Full step
    for _ in range(args.warmup):
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("MLP training step (fwd+bwd+Adam)", ts)


if __name__ == "__main__":
    main()
