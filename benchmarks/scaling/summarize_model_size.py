#!/usr/bin/env python3
"""Aggregates run_model_size_sweep.sh logs (run<R>_<size>_<variant>.log) into one
table per op (forward, training step): mean +/- std over runs for ChAI, PyTorch
eager and torch.compile, and the PyTorch/ChAI speedups, by model size.

Usage: summarize_model_size.py [results_dir] [--num-runs N]"""

import argparse
import glob
import os
import re
import statistics
import sys

SIZES = ["tiny", "small", "base", "medium", "large", "xl"]
VARIANTS = ["chai", "pytorch", "pytorch_compiled"]
OPS = {
    "fwd": [
        "Transformer encoder forward only",
    ],
    "step": [
        "Transformer training step (fwd+bwd+Adam)",
    ],
}

PARSE_RE = re.compile(
    r"^(?P<name>.+?)\s+mean=\s*(?P<mean>[0-9.eE+-]+)\s*us\s+"
    r"std=\s*(?P<std>[0-9.eE+-]+)\s*us",
    re.MULTILINE,
)


def parse_log(path):
    rows = {}
    with open(path) as f:
        text = f.read()
    # The compiled benchmark prints per-mode lines first and its best result last.
    # A later line with the same name overwrites an earlier one, so the best result is kept.
    matches = list(PARSE_RE.finditer(text))
    for m in matches:
        name = m.group("name").strip()
        rows[name] = {"mean": float(m.group("mean")), "std": float(m.group("std"))}
    return rows


def collect(results_dir, size, variant, num_runs):
    """Return dict of op_name -> list of means across runs."""
    out = {}
    for r in range(1, num_runs + 1):
        p = os.path.join(results_dir, f"run{r}_{size}_{variant}.log")
        if not os.path.exists(p):
            continue
        for name, vals in parse_log(p).items():
            out.setdefault(name, []).append(vals["mean"])
    return out


def cell(per_op, name):
    runs = per_op.get(name, [])
    if not runs:
        return (None, None)
    if len(runs) == 1:
        return (runs[0], 0.0)
    return (statistics.mean(runs), statistics.stdev(runs))


def fmt(m, s):
    if m is None:
        return "       -      "
    return f"{m:8.1f}+/-{s:5.1f}"


def speedup(pt_m, chai_m):
    if pt_m is None or chai_m is None or chai_m == 0:
        return None
    return pt_m / chai_m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", nargs="?", default="results_model_size")
    p.add_argument("--num-runs", type=int, default=3)
    args = p.parse_args()

    data = {}
    for sz in SIZES:
        data[sz] = {}
        for v in VARIANTS:
            data[sz][v] = collect(args.results_dir, sz, v, args.num_runs)

    print("=" * 100)
    print(f" Model-size scaling, {args.results_dir}  (NUM_RUNS={args.num_runs})")
    print("=" * 100)

    for op_kind, op_names in OPS.items():
        print()
        print(f"--- {op_kind.upper()} ({op_names[0]}) ---")
        print(f"{'size':<8} | {'ChAI':>14} | {'PT eager':>14} | {'PT compile':>14} | {'sp(eager)':>9} | {'sp(compile)':>11}")
        print("-" * 90)
        for sz in SIZES:
            chai = cell(data[sz]["chai"], op_names[0])
            pt_e = cell(data[sz]["pytorch"], op_names[0])
            pt_c = cell(data[sz]["pytorch_compiled"], op_names[0])
            sp_e = speedup(pt_e[0], chai[0])
            sp_c = speedup(pt_c[0], chai[0])
            sp_e_s = f"{sp_e:8.2f}x" if sp_e else "      -"
            sp_c_s = f"{sp_c:10.2f}x" if sp_c else "        -"
            print(f"{sz:<8} | {fmt(*chai)} | {fmt(*pt_e)} | {fmt(*pt_c)} | {sp_e_s} | {sp_c_s}")


if __name__ == "__main__":
    main()
