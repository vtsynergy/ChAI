#!/usr/bin/env python3
"""Full-zoo 4-way table: ChAI eager | ChAI+CUDA-Graphs | PyTorch eager |
PyTorch torch.compile(reduce-overhead). Fused Adam on all contenders.
Steady-state training-step throughput (higher = faster); mean over runs.
Usage: summarize_zoo_4way.py <results_zoo4way_<arch>> [--num-runs N]"""
import argparse, os, re, statistics

MODELS = [
    ("vgg11", "img/s"), ("vgg13", "img/s"), ("vgg16", "img/s"), ("vgg19", "img/s"),
    ("resnet18", "img/s"), ("resnet34", "img/s"), ("resnet50", "img/s"),
    ("resnet101", "img/s"), ("resnet152", "img/s"), ("lenet5", "img/s"),
    ("alexnet", "img/s"), ("densenet121", "img/s"), ("squeezenet", "img/s"),
    ("googlenet", "img/s"), ("nin", "img/s"), ("mlp", "img/s"),
    ("vit", "img/s"), ("mlpmixer", "img/s"),
    ("gpt", "tok/s"), ("bert", "tok/s"), ("lstm", "tok/s"), ("gru", "tok/s"),
]
VARIANTS = ["chai_eager", "chai_graphs", "pt_eager", "pt_compile"]
THR = re.compile(r"throughput:\s*train=\s*([0-9.]+)")


def grab(path):
    if not os.path.exists(path):
        return None
    m = THR.search(open(path, errors="ignore").read())
    return float(m.group(1)) if m else None


def mean_of(d, m, side, n):
    vals = [grab(os.path.join(d, f"run{r}_{m}_{side}.log")) for r in range(1, n + 1)]
    vals = [v for v in vals if v]
    return statistics.mean(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--num-runs", type=int, default=2)
    a = ap.parse_args()
    d, n = a.dir, a.num_runs
    print(f"\n=== Full-zoo 4-way training-step throughput, {d} (fused Adam) ===")
    hdr = (f"{'model':12} {'unit':6} {'ChAI eager':>12} {'ChAI+Graphs':>12} "
           f"{'PT eager':>12} {'PT compile':>12} | {'best':>11}  {'ChAIbest/PT_best':>16}")
    print(hdr); print("-" * len(hdr))
    labels = {"chai_eager": "ChAI eager", "chai_graphs": "ChAI+Graphs",
              "pt_eager": "PT eager", "pt_compile": "PT compile"}
    wins = {"ChAI eager": 0, "ChAI+Graphs": 0, "PT eager": 0, "PT compile": 0}
    for m, unit in MODELS:
        v = {s: mean_of(d, m, s, n) for s in VARIANTS}
        avail = {s: x for s, x in v.items() if x}
        best = max(avail, key=avail.get) if avail else None
        if best:
            wins[labels[best]] += 1
        chai_best = max([x for s, x in v.items() if s.startswith("chai") and x], default=None)
        pt_best = max([x for s, x in v.items() if s.startswith("pt") and x], default=None)
        ratio = f"{chai_best/pt_best:.3f}x" if (chai_best and pt_best) else "n/a"
        def f(s):
            return f"{v[s]:12.0f}" if v[s] else f"{'n/a':>12}"
        bl = labels[best] if best else "-"
        print(f"{m:12} {unit:6} {f('chai_eager')} {f('chai_graphs')} {f('pt_eager')} "
              f"{f('pt_compile')} | {bl:>11}  {ratio:>16}")
    print("\nbest-of-each-side ratio = max(ChAI eager,+Graphs) / max(PT eager,compile)  (>1 => ChAI's best is faster)")
    print("per-contender count of fastest-in-row:", {k: w for k, w in wins.items()})
    print("n/a = that contender failed to run/capture/compile for that model.")


if __name__ == "__main__":
    main()
