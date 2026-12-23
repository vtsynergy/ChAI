#!/usr/bin/env python3
"""Four-way GPT table from run_4way.sh logs: ChAI eager, ChAI + CUDA Graphs,
PyTorch eager and PyTorch torch.compile(reduce-overhead). Prints training-step
tok/s (from the mean step latency) by parameter size.

Usage: summarize_4way.py <results_4way_<arch>> [--num-runs N]"""
import argparse
import os
import re
import statistics

TAGS = ["p01_0p5M", "p02_3M", "p03_25M", "p04_85M"]
B, S = 16, 256
STEP_RE = re.compile(r"training step.*?mean=\s*([0-9.]+)\s*us")
PARAM_RE = re.compile(r"params=\d+\s*\(([0-9]+)\s*scalars\)")
VARIANTS = [("chai_eager", "ChAI eager"), ("chai_graphs", "ChAI+Graphs"),
            ("pt_eager", "PT eager"), ("pt_compile", "PT compile")]


def grab(path, rgx):
    if not os.path.exists(path):
        return None
    m = rgx.search(open(path, errors="ignore").read())
    return float(m.group(1)) if m else None


def mean_step(d, tag, side, n):
    vals = [grab(os.path.join(d, f"run{r}_{tag}_{side}.log"), STEP_RE) for r in range(1, n + 1)]
    vals = [v for v in vals if v]
    return statistics.mean(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--num-runs", type=int, default=2)
    a = ap.parse_args()
    d, n = a.dir, a.num_runs
    tok = B * S
    print(f"\n=== 4-way GPT, {d} (batch{B}, seq{S}; training-step tok/s; matched per-tensor Adam) ===")
    print(f"{'#params':>9} | {'ChAI eager':>11} {'ChAI+Graphs':>12} {'PT eager':>11} {'PT compile':>11} | best")
    print("-" * 80)
    for tag in TAGS:
        params = None
        for r in range(1, n + 1):
            params = grab(os.path.join(d, f"run{r}_{tag}_pt_eager.log"), PARAM_RE) or params
        steps = {k: mean_step(d, tag, k, n) for k, _ in VARIANTS}
        thr = {k: (tok * 1e6 / v if v else None) for k, v in steps.items()}
        pm = f"{params/1e6:7.1f}M" if params else "    n/a"
        def f(k):
            return f"{thr[k]:11.0f}" if thr[k] else "        n/a"
        avail = {k: v for k, v in thr.items() if v}
        best = max(avail, key=avail.get) if avail else "-"
        bestname = dict(VARIANTS).get(best, "-")
        print(f"{pm:>9} | {f('chai_eager')} {f('chai_graphs')} {f('pt_eager')} {f('pt_compile')} | {bestname}")
    print("\n(tok/s from training-step latency; higher = faster. ChAI+Graphs & PT compile both")
    print(" use CUDA Graphs to cut launch overhead; PT compile additionally fuses via Inductor.)")


if __name__ == "__main__":
    main()
