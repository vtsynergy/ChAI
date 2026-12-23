#!/usr/bin/env python3
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model  # noqa: E402

IS_LM = {"gpt": True, "lstm": True, "gru": True, "resnet50": False, "alexnet": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-bin", default="enwik8_train.bin")
    p.add_argument("--meta-txt", default="enwik8_meta.txt")
    p.add_argument("--ckpt", default="ckpt_pt")
    p.add_argument("--resume", default="")
    p.add_argument("--max-steps", type=int, default=100_000_000)
    p.add_argument("--max-seconds", type=float, default=1e9)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    # LM/RNN
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--emb-dim", type=int, default=512)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--dim-ff", type=int, default=2048)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=205)
    p.add_argument("--max-len", type=int, default=256)
    # vision
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=6)
    p.add_argument("--alex-resize", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()
    args.max_len = max(args.max_len, args.seq)

    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    is_lm = IS_LM[args.model]

    if is_lm:
        meta = open(os.path.join(args.data_dir, args.meta_txt)).read().split()
        args.vocab = int(meta[0]); ntok = int(meta[1])
        data = torch.from_numpy(np.fromfile(os.path.join(args.data_dir, args.train_bin), dtype="<i8"))
        print(f"[data] vocab={args.vocab} tokens={ntok}", flush=True)
    else:
        meta = open(os.path.join(args.data_dir, "cifar_meta.txt")).read().split()
        nimg = int(meta[0]); args.num_classes = int(meta[1])
        imgs = torch.from_numpy(np.fromfile(os.path.join(args.data_dir, "cifar_train.bin"),
                                            dtype="<f4").reshape(nimg, 3, 32, 32))
        lbls = torch.from_numpy(np.fromfile(os.path.join(args.data_dir, "cifar_labels.bin"), dtype="<i8"))
        print(f"[data] images={nimg} classes={args.num_classes}", flush=True)

    model = build_model(args).to(dev).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False, fused=False)  # matched per-tensor
    nparams = sum(1 for _ in model.parameters())
    print(f"[model] {args.model} params={nparams}", flush=True)

    step = 0
    if args.resume and os.path.exists(args.resume + ".pt"):
        ck = torch.load(args.resume + ".pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"[resume] loaded '{args.resume}' at step {step}", flush=True)

    g = torch.Generator().manual_seed(args.seed + step)

    def save_ckpt(prefix, step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, prefix + ".pt")

    BL = args.batch * args.seq
    arangeL = torch.arange(args.seq)
    t0 = time.perf_counter(); lastT = t0; lastS = step
    measT = t0; measS = step; measuring = False
    sentinel = args.ckpt + ".requeue"

    while step < args.max_steps:
        if is_lm:
            starts = torch.randint(0, ntok - args.seq - 1, (args.batch,), generator=g)
            idx = starts[:, None] + arangeL[None, :]
            x = data[idx].to(dev, non_blocking=True)
            y = data[idx + 1].reshape(-1).to(dev, non_blocking=True)
        else:
            sel = torch.randint(0, nimg, (args.batch,), generator=g)
            x = imgs[sel].to(dev, non_blocking=True)
            y = lbls[sel].to(dev, non_blocking=True)
            if args.model == "alexnet":
                x = F.interpolate(x, size=(args.alex_resize, args.alex_resize),
                                  mode="bilinear", align_corners=False)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        if is_lm:
            loss = F.cross_entropy(logits.reshape(-1, args.vocab), y)
        else:
            loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        step += 1

        if step % args.log_every == 0:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if not measuring:
                measuring = True; measT = now; measS = step
            units = BL if is_lm else args.batch
            inst = (step - lastS) * units / (now - lastT)
            avg = (step - measS) * units / (now - measT) if step > measS else inst
            ul = "tok/s" if is_lm else "img/s"
            print(f"[step {step}] elapsed={now-t0:.1f} s  loss={loss.item():.4f}  "
                  f"inst={inst:.0f} {ul}  avg={avg:.0f} {ul}", flush=True)
            if step == args.log_every:
                print(f"[mem] peak CUDA = {torch.cuda.max_memory_allocated()//1024//1024} MiB", flush=True)
            lastT = now; lastS = step
            if now - t0 >= args.max_seconds:
                save_ckpt(args.ckpt, step); print("[time] exit", flush=True); return
        if step % args.ckpt_every == 0:
            save_ckpt(args.ckpt, step); print(f"[checkpoint] step {step}", flush=True)
        if os.path.exists(sentinel):
            save_ckpt(args.ckpt, step); os.remove(sentinel); print("[requeue] exit", flush=True); return

    save_ckpt(args.ckpt, step); print(f"[done] step {step}", flush=True)


if __name__ == "__main__":
    main()
