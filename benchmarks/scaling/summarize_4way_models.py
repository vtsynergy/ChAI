#!/usr/bin/env python3
"""4-way table for ResNet50/AlexNet/LSTM/GRU: ChAI eager / ChAI+CUDA-Graphs /
PyTorch eager / PyTorch torch.compile(reduce-overhead). Parses the steady-state
training-step throughput line from each log.
Usage: summarize_4way_models.py <results_4way_models_<arch>> [--num-runs N]"""
import argparse
import os
import re
import statistics

MODELS = [("resnet50", "img/s"), ("alexnet", "img/s"), ("lstm", "tok/s"), ("gru", "tok/s")]
THR_RE = re.compile(r"throughput:\s*train=\s*([0-9.]+)")
VARIANTS = ["chai_eager", "chai_graphs", "pt_eager", "pt_compile"]


def grab(path):
    if not os.path.exists(path):
        return None
    m = THR_RE.search(open(path, errors="ignore").read())
    return float(m.group(1)) if m else None


def mean_thr(d, m, side, n):
    vals = [grab(os.path.join(d, f"run{r}_{m}_{side}.log")) for r in range(1, n + 1)]
    vals = [v for v in vals if v]
    return statistics.mean(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--num-runs", type=int, default=2)
    a = ap.parse_args()
    d, n = a.dir, a.num_runs
    print(f"\n=== 4-way (ResNet50/AlexNet/LSTM/GRU), {d}  (matched per-tensor Adam) ===")
    print(f"{'model':10} {'unit':6} {'ChAI eager':>11} {'ChAI+Graphs':>12} {'PT eager':>11} {'PT compile':>11} | best")
    print("-" * 86)
    for m, unit in MODELS:
        v = {s: mean_thr(d, m, s, n) for s in VARIANTS}
        avail = {s: x for s, x in v.items() if x}
        best = max(avail, key=avail.get) if avail else "-"
        labels = {"chai_eager": "ChAI eager", "chai_graphs": "ChAI+Graphs",
                  "pt_eager": "PT eager", "pt_compile": "PT compile"}
        def f(s):
            return f"{v[s]:11.0f}" if v[s] else "        n/a"
        print(f"{m:10} {unit:6} {f('chai_eager')} {f('chai_graphs')} {f('pt_eager')} {f('pt_compile')} | {labels.get(best,'-')}")
    print("\n(steady-state training-step throughput; higher=faster. n/a = that mode failed/unsupported,")
    print(" e.g. torch.compile(reduce-overhead) on a cuDNN RNN. ChAI has NO kernel fusion.)")


if __name__ == "__main__":
    main()
