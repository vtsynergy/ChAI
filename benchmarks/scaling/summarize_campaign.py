#!/usr/bin/env python3
"""Summarize the real-training campaign: steady-state throughput (last 'avg=' line)
+ final loss + peak mem per (model, framework), with the ChAI/PyTorch speed ratio.
Usage: summarize_campaign.py <results_campaign/<arch>>  (one dir per arch)"""
import os
import re
import sys

MODELS = ["gpt", "lstm", "gru", "resnet50", "alexnet"]
AVG_RE = re.compile(r"avg=\s*([0-9.]+)\s*(tok/s|img/s)")
LOSS_RE = re.compile(r"loss=\s*([0-9.eE+-]+)")
MEM_RE = re.compile(r"peak CUDA\s*=?\s*([0-9]+)\s*MiB")
STEP_RE = re.compile(r"\[step\s+(\d+)\]")


def parse(path):
    if not os.path.exists(path):
        return None
    txt = open(path, errors="ignore").read()
    avgs = AVG_RE.findall(txt)
    losses = LOSS_RE.findall(txt)
    mems = MEM_RE.findall(txt)
    steps = STEP_RE.findall(txt)
    if not avgs:
        return None
    thr, unit = float(avgs[-1][0]), avgs[-1][1]
    return {
        "thr": thr, "unit": unit,
        "loss": float(losses[-1]) if losses else None,
        "mem": int(mems[-1]) if mems else None,
        "step": int(steps[-1]) if steps else None,
    }


def main():
    d = sys.argv[1]
    print(f"\n=== Real-training campaign, {d} ===")
    print(f"{'model':10} {'unit':6} {'ChAI':>12} {'PyTorch':>12} {'ChAI/PT':>9} "
          f"{'ChAI loss':>10} {'PT loss':>9} {'ChAI MiB':>9} {'PT MiB':>8} {'steps(C/P)':>14}")
    print("-" * 112)
    for m in MODELS:
        c = parse(os.path.join(d, f"{m}_chai.out"))
        p = parse(os.path.join(d, f"{m}_pytorch.out"))
        if not c and not p:
            continue
        unit = (c or p)["unit"]
        cthr = c["thr"] if c else None
        pthr = p["thr"] if p else None
        ratio = (cthr / pthr) if (cthr and pthr) else None
        def f(x, w=12, prec=0):
            return f"{x:{w}.{prec}f}" if x is not None else " " * (w - 3) + "n/a"
        print(f"{m:10} {unit:6} {f(cthr)} {f(pthr)} "
              f"{(str(round(ratio,3))+'x') if ratio else 'n/a':>9} "
              f"{f(c['loss'] if c else None,10,3)} {f(p['loss'] if p else None,9,3)} "
              f"{f(c['mem'] if c else None,9)} {f(p['mem'] if p else None,8)} "
              f"{(str(c['step'] if c else '-')+'/'+str(p['step'] if p else '-')):>14}")
    print("\n(throughput = steady-state avg; ratio >1 = ChAI faster. Matched per-tensor Adam both sides.)")


if __name__ == "__main__":
    main()
