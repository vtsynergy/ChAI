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
    bound_w = math.sqrt(5.0) * math.sqrt(3.0 / in_f)
    w = torch.empty(out_f, in_f, device=device).uniform_(-bound_w, bound_w)
    bound_b = 1.0 / math.sqrt(in_f)
    b = torch.empty(out_f, device=device).uniform_(-bound_b, bound_b)
    w.requires_grad_(True); b.requires_grad_(True)
    return w, b


def init_layernorm(d, device):
    w = torch.ones(d, device=device).requires_grad_(True)
    b = torch.zeros(d, device=device).requires_grad_(True)
    return w, b


class RawTransformerEncoderLayer:
    """Plain object (not nn.Module). Holds parameters as raw tensors."""

    def __init__(self, d_model, n_head, dim_ff, device):
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head

        self.wq, self.bq = init_linear(d_model, d_model, device)
        self.wk, self.bk = init_linear(d_model, d_model, device)
        self.wv, self.bv = init_linear(d_model, d_model, device)
        self.wo, self.bo = init_linear(d_model, d_model, device)
        self.w1, self.b1 = init_linear(dim_ff, d_model, device)
        self.w2, self.b2 = init_linear(d_model, dim_ff, device)
        self.ln1_w, self.ln1_b = init_layernorm(d_model, device)
        self.ln2_w, self.ln2_b = init_layernorm(d_model, device)

    def parameters(self):
        return [self.wq, self.bq, self.wk, self.bk, self.wv, self.bv,
                self.wo, self.bo, self.w1, self.b1, self.w2, self.b2,
                self.ln1_w, self.ln1_b, self.ln2_w, self.ln2_b]

    def forward(self, x):
        B, L, _ = x.shape
        # Pre-LN self-attention
        h = F.layer_norm(x, [self.d_model], self.ln1_w, self.ln1_b)
        q = F.linear(h, self.wq, self.bq).view(B, L, self.n_head, self.d_head).transpose(1, 2)
        k = F.linear(h, self.wk, self.bk).view(B, L, self.n_head, self.d_head).transpose(1, 2)
        v = F.linear(h, self.wv, self.bv).view(B, L, self.n_head, self.d_head).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, L, self.d_model)
        attn = F.linear(attn, self.wo, self.bo)
        x = x + attn
        # Pre-LN FFN
        h = F.layer_norm(x, [self.d_model], self.ln2_w, self.ln2_b)
        h = F.linear(h, self.w1, self.b1)
        h = F.relu(h)
        h = F.linear(h, self.w2, self.b2)
        return x + h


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

    print("PyTorch Transformer benchmark (bare libtorch, no nn.Module)")
    print(f"B={args.batch} L={args.seq} d_model={args.d_model} "
          f"n_head={args.n_head} dim_ff={args.dim_ff}")
    print(f"warmup={args.warmup} timed={args.iters}")
    print(f"device={dev}")
    if dev.type == "cuda":
        print(f"cuda device: {torch.cuda.get_device_name(0)}")
    print(f"torch.get_num_threads() = {torch.get_num_threads()}")
    print()

    layer = RawTransformerEncoderLayer(args.d_model, args.n_head, args.dim_ff, dev)
    x = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    target = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    opt = torch.optim.Adam(layer.parameters(), lr=1e-3)

    for _ in range(args.warmup):
        layer.forward(x)
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        layer.forward(x)
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("Transformer encoder forward only", ts)

    for _ in range(args.warmup):
        opt.zero_grad()
        out = layer.forward(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
    _sync()
    ts = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        out = layer.forward(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
        _sync()
        t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    report("Transformer training step (fwd+bwd+Adam)", ts)

    print(f"Total parameter tensors: {len(layer.parameters())}")


if __name__ == "__main__":
    main()
