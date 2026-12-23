#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pytorch"))
from models import build_model # noqa: E402

LOADABLE_BUF = ("running_mean", "running_var")


def is_vision(model):
    return model in ("resnet50", "alexnet")


def save_bin(path, arr):
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)


def make_batches(args):
    """K fixed batches, generated once with a dedicated seed (data == shared)."""
    g = torch.Generator(device="cpu").manual_seed(4321)
    xs, ys = [], []
    for _ in range(args.num_batches):
        if is_vision(args.model):
            x = torch.randn(args.batch, 3, args.img_h, args.img_w, generator=g)
            y = torch.randint(0, args.num_classes, (args.batch,), generator=g)
        else:
            x = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g)
            y = torch.randint(0, args.vocab, (args.batch * args.seq,), generator=g)
        xs.append(x); ys.append(y)
    return xs, ys


def loss_of(args, logits, target):
    if is_vision(args.model):
        return torch.nn.functional.cross_entropy(logits, target)
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--mode", required=True, choices=["dump", "train"])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--opt", choices=["adam", "sgd"], default="adam")
    # Adam numerical path. ChAI matches 'forloop' (per-tensor). 'foreach' and
    # 'fused' are PyTorch's other paths; their divergence from each other is the
    # reference spread between two correct implementations.
    p.add_argument("--adam-impl", choices=["forloop", "foreach", "fused"], default="forloop")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--num-batches", type=int, default=64)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--run-id", type=int, default=1)
    # model dims
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=32)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=1)
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=256)
    p.add_argument("--max-len", type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    model = build_model(args)

    if args.mode == "dump":
        os.makedirs(args.dir, exist_ok=True)
        with open(os.path.join(args.dir, "params.txt"), "w") as f:
            for name, prm in model.named_parameters():
                save_bin(os.path.join(args.dir, name + ".bin"), prm.detach().cpu().numpy())
                f.write(name + " " + " ".join(str(s) for s in prm.shape) + "\n")
        with open(os.path.join(args.dir, "buffers.txt"), "w") as f:
            for name, buf in model.named_buffers():
                if name.split(".")[-1] in LOADABLE_BUF:
                    save_bin(os.path.join(args.dir, name + ".bin"), buf.detach().cpu().numpy())
                    f.write(name + " " + " ".join(str(s) for s in buf.shape) + "\n")
        xs, ys = make_batches(args)
        for k, (x, y) in enumerate(zip(xs, ys)):
            save_bin(os.path.join(args.dir, f"xb_{k}.bin"), x.cpu().numpy())
            save_bin(os.path.join(args.dir, f"yb_{k}.bin"), y.cpu().numpy())
        open(os.path.join(args.dir, "batches.txt"), "w").write(str(args.num_batches) + "\n")
        json.dump(vars(args), open(os.path.join(args.dir, "config.json"), "w"), indent=2)
        print(f"[dump] {args.model}: {sum(1 for _ in model.named_parameters())} params, "
              f"{args.num_batches} batches -> {args.dir}")
        return

    # mode == train
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    def load_bin(name, shape):
        return torch.from_numpy(
            np.fromfile(os.path.join(args.dir, name + ".bin"), dtype="<f4").reshape(shape).copy())

    sd = model.state_dict()
    for line in open(os.path.join(args.dir, "params.txt")):
        toks = line.split()
        sd[toks[0]].copy_(load_bin(toks[0], [int(s) for s in toks[1:]]))
    for line in open(os.path.join(args.dir, "buffers.txt")):
        toks = line.split()
        if toks:
            sd[toks[0]].copy_(load_bin(toks[0], [int(s) for s in toks[1:]]))
    model.load_state_dict(sd)
    model.eval() # dropout off; neither model has BatchNorm
    model.to(dev)

    K = int(open(os.path.join(args.dir, "batches.txt")).read().split()[0])
    xb, yb = [], []
    for k in range(K):
        x = torch.from_numpy(np.fromfile(os.path.join(args.dir, f"xb_{k}.bin"), dtype="<f4"))
        y = torch.from_numpy(np.fromfile(os.path.join(args.dir, f"yb_{k}.bin"), dtype="<f4")).long()
        if is_vision(args.model):
            x = x.reshape(args.batch, 3, args.img_h, args.img_w)
        else:
            x = x.reshape(args.batch, args.seq).long()
        xb.append(x.to(dev)); yb.append(y.to(dev))

    if args.opt == "adam":
        kw = dict(lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        kw.update({"forloop": dict(foreach=False, fused=False),
                   "foreach": dict(foreach=True, fused=False),
                   "fused": dict(foreach=False, fused=True)}[args.adam_impl])
        opt = torch.optim.Adam(model.parameters(), **kw)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr)

    for s in range(1, args.steps + 1):
        k = (s - 1) % K
        opt.zero_grad(set_to_none=True)
        loss = loss_of(args, model(xb[k]), yb[k])
        loss.backward()
        opt.step()
        if s % args.log_every == 0 or s == 1:
            print(f"step {s} loss {loss.item():.6f}", flush=True)


if __name__ == "__main__":
    main()
