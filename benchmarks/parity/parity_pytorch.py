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


def make_data(args):
    g = torch.Generator(device="cpu").manual_seed(1234)
    if is_vision(args.model):
        x = torch.randn(args.batch, 3, args.img_h, args.img_w, generator=g)
        y = torch.randint(0, args.num_classes, (args.batch,), generator=g)
    else:
        x = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g)
        y = torch.randint(0, args.vocab, (args.batch * args.seq,), generator=g)
    return x, y


def loss_of(args, logits, target):
    if is_vision(args.model):
        return torch.nn.functional.cross_entropy(logits, target)
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--mode", required=True, choices=["dump", "train"])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=32)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=1)
    p.add_argument("--seq", type=int, default=16)
    p.add_argument("--vocab", type=int, default=64)
    p.add_argument("--emb-dim", type=int, default=64)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--dim-ff", type=int, default=128)
    p.add_argument("--max-len", type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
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
        x, y = make_data(args)
        save_bin(os.path.join(args.dir, "input.bin"), x.cpu().numpy())
        open(os.path.join(args.dir, "input.shape"), "w").write(" ".join(str(s) for s in x.shape))
        save_bin(os.path.join(args.dir, "target.bin"), y.cpu().numpy())
        open(os.path.join(args.dir, "target.shape"), "w").write(" ".join(str(s) for s in y.shape))
        json.dump(vars(args), open(os.path.join(args.dir, "config.json"), "w"), indent=2)
        print(f"[dump] {args.model}: {sum(1 for _ in model.named_parameters())} params -> {args.dir}")
        return

    # mode == train
    def load_bin(name, shape):
        return torch.from_numpy(
            np.fromfile(os.path.join(args.dir, name + ".bin"), dtype="<f4").reshape(shape).copy())

    sd = model.state_dict()
    for line in open(os.path.join(args.dir, "params.txt")):
        toks = line.split()
        name, shape = toks[0], [int(s) for s in toks[1:]]
        sd[name].copy_(load_bin(name, shape))
    for line in open(os.path.join(args.dir, "buffers.txt")):
        toks = line.split()
        if not toks:
            continue
        name, shape = toks[0], [int(s) for s in toks[1:]]
        sd[name].copy_(load_bin(name, shape))
    model.load_state_dict(sd)
    model.eval() # deterministic: dropout off, BN uses shared running stats

    in_shape = [int(s) for s in open(os.path.join(args.dir, "input.shape")).read().split()]
    x = torch.from_numpy(np.fromfile(os.path.join(args.dir, "input.bin"), dtype="<f4").reshape(in_shape).copy())
    if not is_vision(args.model):
        x = x.long()
    y = torch.from_numpy(np.fromfile(os.path.join(args.dir, "target.bin"), dtype="<f4")).long()

    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    for s in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = loss_of(args, model(x), y)
        loss.backward()
        opt.step()
        print(f"step {s} loss {loss.item():.6f}", flush=True)


if __name__ == "__main__":
    main()
