#!/usr/bin/env python3
"""PyTorch transformer encoder-layer benchmark, torch.compile() variants.

Three compile modes:
  default          standard Inductor compile
  reduce-overhead  uses CUDA graphs (mainly for GPU; on CPU it may add overhead)
  max-autotune     autotunes kernels

The warmup is longer (50 iterations) so compilation is not timed. The eager run
is timed too, and the best compile mode is reported at the end.

Requires Python 3.10, 3.11 or 3.12 (Dynamo does not support Python 3.13)."""

import argparse
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_ff, dropout_p=0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_p = dropout_p

    def _split(self, t, B, L):
        return t.view(B, L, self.n_head, self.d_head).transpose(1, 2)

    def _combine(self, t, B, L):
        return t.transpose(1, 2).contiguous().view(B, L, self.d_model)

    def _attn(self, x):
        B, L, _ = x.shape
        q = self._split(self.q_proj(x), B, L)
        k = self._split(self.k_proj(x), B, L)
        v = self._split(self.v_proj(x), B, L)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        return self.out_proj(self._combine(a, B, L))

    def forward(self, x):
        attn = self._attn(self.norm1(x))
        x = x + F.dropout(attn, p=self.dropout_p, training=self.training)
        ffn = self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x + F.dropout(ffn, p=self.dropout_p, training=self.training)


def report(name, times_us):
    times_us.sort()
    mean = statistics.mean(times_us)
    std = statistics.stdev(times_us)
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(f"{name:<40} mean={mean:9.2f} us  std={std:9.2f} us  p50={p50:9.2f} us  p95={p95:9.2f} us")
    return mean


def time_fn(fn, warmup, iters, sync):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    return ts


def time_step(opt, layer, x, target, warmup, iters, sync):
    def step():
        opt.zero_grad()
        out = layer(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
    for _ in range(warmup):
        step()
    sync()
    ts = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        step()
        sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    return ts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=256)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=50,
                   help="extra warmup so compile time is amortized")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--modes", default="default,reduce-overhead,max-autotune",
                   help="comma-separated torch.compile modes to test")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    print("PyTorch Transformer benchmark (torch.compile, multi-mode)")
    print(f"py = {sys.version.split()[0]}  torch = {torch.__version__}")
    print(f"B={args.batch} L={args.seq} d_model={args.d_model} "
          f"n_head={args.n_head} dim_ff={args.dim_ff}")
    print(f"warmup={args.warmup} timed={args.iters}")
    print(f"device={dev}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    x = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    target = torch.randn(args.batch, args.seq, args.d_model, device=dev)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # Eager baseline
    layer = TransformerEncoderLayer(args.d_model, args.n_head, args.dim_ff).to(dev)
    layer.train()
    opt = torch.optim.Adam(layer.parameters(), lr=1e-3)
    ts = time_fn(lambda: layer(x), args.warmup, args.iters, _sync)
    eager_fwd = report("eager: Transformer encoder forward only", ts)
    ts = time_step(opt, layer, x, target, args.warmup, args.iters, _sync)
    eager_step = report("eager: Transformer training step (fwd+bwd+Adam)", ts)
    print()

    results = {"eager": (eager_fwd, eager_step)}

    for mode in modes:
        print(f"torch.compile(mode='{mode}')")
        layer = TransformerEncoderLayer(args.d_model, args.n_head, args.dim_ff).to(dev)
        layer.train()
        opt = torch.optim.Adam(layer.parameters(), lr=1e-3)
        try:
            compiled = torch.compile(layer, mode=mode)
        except Exception as e:
            print(f"torch.compile(mode='{mode}') failed: {e}")
            results[mode] = (None, None)
            continue
        try:
            ts = time_fn(lambda: compiled(x), args.warmup, args.iters, _sync)
            cfwd = report(f"compile[{mode}]: Transformer encoder forward only", ts)
            ts = time_step(opt, compiled, x, target, args.warmup, args.iters, _sync)
            cstep = report(f"compile[{mode}]: Transformer training step (fwd+bwd+Adam)", ts)
            results[mode] = (cfwd, cstep)
        except Exception as e:
            print(f"compile[{mode}] run failed: {e}")
            results[mode] = (None, None)
        print()

    # Best-of-modes summary line
    print("best compile result (for plotting)")
    best_fwd = min((v[0] for v in results.values() if v[0] is not None), default=None)
    best_step = min((v[1] for v in results.values() if v[1] is not None), default=None)
    if best_fwd is not None:
        # plain labels, without the mode prefix, so the summarizer matches them
        print(f"Transformer encoder forward only         mean={best_fwd:9.2f} us  "
              f"std=    0.00 us  p50={best_fwd:9.2f} us  p95={best_fwd:9.2f} us")
    if best_step is not None:
        print(f"Transformer training step (fwd+bwd+Adam) mean={best_step:9.2f} us  "
              f"std=    0.00 us  p50={best_step:9.2f} us  p95={best_step:9.2f} us")


if __name__ == "__main__":
    main()
