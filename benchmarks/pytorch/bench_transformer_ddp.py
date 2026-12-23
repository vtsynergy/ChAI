#!/usr/bin/env python3
"""PyTorch transformer encoder-layer DDP benchmark for multi-GPU scaling.

Single-node multi-GPU data-parallel training using torch.distributed + DDP.
Each rank trains a per-rank batch slice; gradients are all-reduced via NCCL.

Usage (single-node, N GPUs):
    torchrun --standalone --nproc_per_node=N bench_transformer_ddp.py [args]

Rank 0 reports the timings (every rank does the same work). For weak scaling,
keep --batch-per-gpu fixed and vary --nproc_per_node. For strong scaling, fix the
total batch and pass total / N as --batch-per-gpu.
"""

import argparse
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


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
    std = statistics.stdev(times_us) if len(times_us) > 1 else 0.0
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(f"{name:<48} mean={mean:9.2f} us  std={std:9.2f} us  "
          f"p50={p50:9.2f} us  p95={p95:9.2f} us")


def main():
    p = argparse.ArgumentParser()
    # Model
    p.add_argument("--batch-per-gpu", type=int, default=4,
                   help="Per-rank batch size; total batch = batch_per_gpu * world_size")
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=256)
    # Timing
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # torchrun sets these env vars
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))

    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    # NCCL process group (gloo would be the CPU fallback).
    dist.init_process_group(backend="nccl")

    if rank == 0:
        print("=== PyTorch Transformer DDP benchmark ===")
        print(f"world_size={world_size}  backend=nccl")
        print(f"B_per_gpu={args.batch_per_gpu}  total_B={args.batch_per_gpu * world_size}")
        print(f"L={args.seq}  d_model={args.d_model}  "
              f"n_head={args.n_head}  dim_ff={args.dim_ff}")
        print(f"warmup={args.warmup}  timed={args.iters}")
        print(f"torch={torch.__version__}  cuda={torch.cuda.get_device_name(0)}")
        print(f"NCCL: {torch.cuda.nccl.version()}")
        print()

    # Build model on this rank's GPU and wrap with DDP
    layer = TransformerEncoderLayer(args.d_model, args.n_head, args.dim_ff,
                                    dropout_p=0.0).to(dev)
    layer.train()
    model = DDP(layer, device_ids=[local_rank], output_device=local_rank)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Per-rank batch slice
    x = torch.randn(args.batch_per_gpu, args.seq, args.d_model, device=dev)
    target = torch.randn(args.batch_per_gpu, args.seq, args.d_model, device=dev)

    def step():
        opt.zero_grad()
        out = model(x)
        loss = F.mse_loss(out, target)
        loss.backward()    # DDP triggers all-reduce here
        opt.step()

    # Forward-only timing (no DDP all-reduce involved on forward path)
    for _ in range(args.warmup):
        model(x)
    torch.cuda.synchronize()
    dist.barrier()
    ts = []
    for _ in range(args.iters):
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    if rank == 0:
        report("DDP Transformer forward only", ts)

    # Full training step (with all-reduce on backward)
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    ts = []
    for _ in range(args.iters):
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    if rank == 0:
        report("DDP Transformer training step", ts)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
