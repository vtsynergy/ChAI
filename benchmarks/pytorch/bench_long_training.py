#!/usr/bin/env python3
"""PyTorch sustained training benchmark, multi-layer transformer encoder.

Same architecture and workload as benchmarks/chai/bench_long_training.chpl:
Pre-LN encoder layers, no dropout, MSE loss to a synthetic target, Adam.

Two paths: eager (default) and torch.compile(mode='reduce-overhead').
"""

import argparse
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class PreLNEncoderLayer(nn.Module):
    """Pre-LN transformer encoder layer with the structure of ChAI's
    BridgeTransformerEncoderLayer."""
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

    def _attn(self, x):
        B, L, _ = x.shape
        def split(t): return t.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        q = split(self.q_proj(x))
        k = split(self.k_proj(x))
        v = split(self.v_proj(x))
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p)
        return self.out_proj(a.transpose(1, 2).contiguous().view(B, L, self.d_model))

    def forward(self, x):
        attn_out = self._attn(self.norm1(x))
        x = x + F.dropout(attn_out, p=self.dropout_p, training=self.training)
        ffn = self.linear2(F.relu(self.linear1(self.norm2(x))))
        return x + F.dropout(ffn, p=self.dropout_p, training=self.training)


class Encoder(nn.Module):
    def __init__(self, num_layers, d_model, n_head, dim_ff):
        super().__init__()
        self.layers = nn.ModuleList(
            PreLNEncoderLayer(d_model, n_head, dim_ff, dropout_p=0.0)
            for _ in range(num_layers))
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for L in self.layers:
            x = L(x)
        return self.final_norm(x)


def main():
    p = argparse.ArgumentParser()
    # Model
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--batch",      type=int, default=16)
    p.add_argument("--seq",        type=int, default=128)
    p.add_argument("--d-model",    type=int, default=768)
    p.add_argument("--n-head",     type=int, default=12)
    p.add_argument("--dim-ff",     type=int, default=3072)
    # Training
    p.add_argument("--max-seconds",  type=int, default=10800)
    p.add_argument("--max-steps",    type=int, default=10**9)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--log-every",    type=int, default=500)
    p.add_argument("--lr",           type=float, default=1e-4)
    # Variant
    p.add_argument("--compile", action="store_true",
                   help="wrap the model with torch.compile(mode='reduce-overhead')")
    p.add_argument("--compile-mode", default="reduce-overhead",
                   choices=["default", "reduce-overhead", "max-autotune"])
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)

    print("=================================================================")
    print(" PyTorch sustained training benchmark")
    print(f" Variant       : {'torch.compile(' + args.compile_mode + ')' if args.compile else 'PyTorch eager'}")
    print(f" Architecture  : {args.num_layers} layers  d_model={args.d_model}"
          f"  n_head={args.n_head}  dim_ff={args.dim_ff}")
    print(f" Workload      : B={args.batch}  L={args.seq}")
    print(f" Budget        : {args.max_seconds} s  /  {args.max_steps} steps")
    print(f" Warmup        : {args.warmup_steps} steps before timing")
    print(f" Log cadence   : every {args.log_every} steps")
    print(f" LR            : {args.lr}")
    print(f" device={dev}  torch={torch.__version__}"
          + (f"  cuda={torch.cuda.get_device_name(0)}" if dev.type == 'cuda' else ''))
    print("=================================================================")

    model = Encoder(args.num_layers, args.d_model, args.n_head, args.dim_ff).to(dev)
    model.train()
    x      = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    target = torch.randn(args.batch, args.seq, args.d_model, device=dev)
    opt    = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_params = sum(1 for _ in model.parameters())
    print(f"Total parameter tensors: {n_params}")

    forward = model
    if args.compile:
        compile_start = time.perf_counter()
        forward = torch.compile(model, mode=args.compile_mode)
        # Touch once so first-call compilation cost shows up here, not in steady state.
        _ = forward(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"[compile] first-call elapsed = {time.perf_counter() - compile_start:.2f}s")

    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)

    def step_iter():
        opt.zero_grad(set_to_none=True)
        out = forward(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
        return loss

    def snapshot_loss():
        with torch.no_grad():
            out = forward(x)
            loss = F.mse_loss(out, target)
        _sync()
        return float(loss.item())

    # Warmup
    print(f"\nWarming up ({args.warmup_steps} steps)...")
    for _ in range(args.warmup_steps):
        step_iter()
    _sync()

    print("\n--- Training begins ---")
    train_start = time.perf_counter()
    last_log_step = 0
    last_log_time = train_start
    early_loss = -1.0
    late_loss = -1.0

    step = 0
    while True:
        _sync()
        step_iter()
        step += 1

        if step % args.log_every == 0:
            _sync()
            now = time.perf_counter()
            steps_since = step - last_log_step
            dt = now - last_log_time
            steps_per_sec = steps_since / dt
            us_per_step = dt * 1e6 / steps_since
            elapsed = now - train_start

            loss_now = snapshot_loss()
            if early_loss < 0:
                early_loss = loss_now
            late_loss = loss_now

            print(f"[step {step}] elapsed={elapsed:.1f} s  "
                  f"loss={loss_now:.4f}  step={us_per_step:.2f} us  "
                  f"thru={steps_per_sec:.1f} steps/s",
                  flush=True)

            last_log_step = step
            last_log_time = now

            if elapsed >= args.max_seconds:
                break
        if step >= args.max_steps:
            break

    _sync()
    total_elapsed = time.perf_counter() - train_start

    print("\n--- Training complete ---")
    print(f"Total steps     : {step}")
    print(f"Wall time       : {total_elapsed:.2f} s")
    print(f"Avg step time   : {total_elapsed * 1e6 / step:.2f} us")
    print(f"Throughput      : {step / total_elapsed:.1f} steps/s")
    print(f"Initial loss    : {early_loss:.4f}")
    print(f"Final loss      : {late_loss:.4f}")
    print(f"Loss decreased  : {late_loss < early_loss}")


if __name__ == "__main__":
    main()
