#!/usr/bin/env python3
import argparse
import statistics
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

    def _split_heads(self, t, B, L):
        return t.view(B, L, self.n_head, self.d_head).transpose(1, 2)

    def _combine_heads(self, t, B, L):
        return t.transpose(1, 2).contiguous().view(B, L, self.d_model)

    def _self_attn(self, x):
        B, L, _ = x.shape
        q = self._split_heads(self.q_proj(x), B, L)
        k = self._split_heads(self.k_proj(x), B, L)
        v = self._split_heads(self.v_proj(x), B, L)
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        return self.out_proj(self._combine_heads(attn, B, L))

    def forward(self, x):
        attn_out = self._self_attn(self.norm1(x))
        attn_drop = F.dropout(attn_out, p=self.dropout_p, training=self.training)
        x = x + attn_drop
        ffn_out = self.linear2(F.relu(self.linear1(self.norm2(x))))
        ffn_drop = F.dropout(ffn_out, p=self.dropout_p, training=self.training)
        return x + ffn_drop


def report(name, times_us):
    times_us.sort()
    mean = statistics.mean(times_us)
    std = statistics.stdev(times_us)
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(f"{name:<40} mean={mean:9.2f} us  std={std:9.2f} us  p50={p50:9.2f} us  p95={p95:9.2f} us")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=256)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    print("PyTorch Transformer encoder-layer training benchmark (nn.Module)")
    print(f"B={args.batch} L={args.seq} d_model={args.d_model} "
          f"n_head={args.n_head} dim_ff={args.dim_ff}")
    print(f"warmup={args.warmup} timed={args.iters}")
    print(f"device={dev}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    layer = TransformerEncoderLayer(args.d_model, args.n_head, args.dim_ff, dropout_p=0.0).to(dev)
    layer.train()
    x = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    target = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    opt = torch.optim.Adam(layer.parameters(), lr=1e-3)

    for _ in range(args.warmup):
        layer(x)
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        layer(x)
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("Transformer encoder forward only", ts)

    for _ in range(args.warmup):
        opt.zero_grad()
        out = layer(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        out = layer(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("Transformer training step (fwd+bwd+Adam)", ts)

    n_params = sum(1 for _ in layer.parameters())
    print(f"Total parameter tensors: {n_params}")


if __name__ == "__main__":
    main()
