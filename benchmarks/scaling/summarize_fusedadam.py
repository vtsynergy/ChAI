#!/usr/bin/env python3
"""Fused-Adam training-step tables from run_fusedadam.sh logs.

Five optimizer variants per model (steady-state training-step throughput,
higher is faster):
  chai_pertensor  ChAI torch::optim::Adam (per-tensor loop)
  chai_fused      ChAI at::_fused_adam_   (single fused kernel)
  pt_matched      PyTorch Adam(foreach=False, fused=False)  (per-tensor)
  pt_default      PyTorch Adam()                             (foreach, the PyTorch default)
  pt_fused        PyTorch Adam(fused=True)                   (same kernel as chai_fused)

Ratios (>1.0 means ChAI is faster):
  flip      = chai_fused / pt_default     (ChAI fused vs default PyTorch)
  a2a-fused = chai_fused / pt_fused       (same kernel on both sides: front-end overhead only)
  within    = chai_fused / chai_pertensor (optimizer-fusion speedup inside ChAI)
  pertensor = chai_pertensor / pt_matched (per-tensor optimizer on both sides)

Usage: summarize_fusedadam.py <results_fusedadam_<arch>> [--num-runs N]"""
import argparse, os, re, statistics

MODELS = [("gpt_0p5M", "tok/s"), ("gpt_3M", "tok/s"), ("gpt_25M", "tok/s"),
          ("gpt_85M", "tok/s"), ("resnet50", "img/s"), ("alexnet", "img/s"),
          ("lstm", "tok/s"), ("gru", "tok/s")]
VARIANTS = ["chai_pertensor", "chai_fused", "pt_matched", "pt_default", "pt_fused"]
THR_RE = re.compile(r"throughput:\s*train=\s*([0-9.]+)")
STEP_RE = re.compile(r"training step \(fwd\+bwd\+opt\) mean=\s*([0-9.]+)")


def grab(path, rx):
    if not os.path.exists(path):
        return None
    m = rx.search(open(path, errors="ignore").read())
    return float(m.group(1)) if m else None


def mean_of(d, m, side, n, rx):
    vals = [grab(os.path.join(d, f"run{r}_{m}_{side}.log"), rx) for r in range(1, n + 1)]
    vals = [v for v in vals if v]
    return statistics.mean(vals) if vals else None


def ratio(a, b):
    return (a / b) if (a and b) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--num-runs", type=int, default=3)
    a = ap.parse_args()
    d, n = a.dir, a.num_runs

    print(f"\n=== Fused-Adam training-step throughput, {d} ===")
    hdr = f"{'model':10} {'unit':6}" + "".join(f"{v:>15}" for v in VARIANTS)
    print(hdr); print("-" * len(hdr))
    rows = []
    for m, unit in MODELS:
        thr = {s: mean_of(d, m, s, n, THR_RE) for s in VARIANTS}
        rows.append((m, unit, thr))
        cells = "".join(f"{thr[s]:15.0f}" if thr[s] else f"{'n/a':>15}" for s in VARIANTS)
        print(f"{m:10} {unit:6}{cells}")

    print(f"\n=== Main ratios ( >1.0 => ChAI faster ) ===")
    h2 = f"{'model':10} {'flip(cf/ptdef)':>16} {'a2a(cf/ptfu)':>14} {'within(cf/cp)':>14} {'pertensor(cp/ptm)':>18}"
    print(h2); print("-" * len(h2))
    for m, unit, thr in rows:
        flip = ratio(thr["chai_fused"], thr["pt_default"])
        a2a = ratio(thr["chai_fused"], thr["pt_fused"])
        within = ratio(thr["chai_fused"], thr["chai_pertensor"])
        pertensor = ratio(thr["chai_pertensor"], thr["pt_matched"])
        def f(x):
            return f"{x:.3f}x" if x else "n/a"
        print(f"{m:10} {f(flip):>16} {f(a2a):>14} {f(within):>14} {f(pertensor):>18}")
    print("\nflip      = chai_fused / pt_default   (vs PyTorch out-of-box Adam)")
    print("a2a-fused = chai_fused / pt_fused      (apples-to-apples; same _fused_adam_ kernel)")
    print("within    = chai_fused / chai_pertensor (optimizer-fusion speedup inside ChAI)")
    print("pertensor = chai_pertensor / pt_matched (prior per-tensor apples-to-apples)")


if __name__ == "__main__":
    main()
