#!/usr/bin/env python3
"""Aggregate per-run benchmark logs into side-by-side tables.

Reads logs named `run{R}_{label}.log` for R in 1..NUM_RUNS (written by run_all.sh)
and prints tables of ChAI, PyTorch nn.Module, PyTorch without nn.Module and
PyTorch torch.compile (when present). Each cell is the across-run mean and std."""

import argparse
import glob
import os
import re
import statistics
import sys


PARSE_RE = re.compile(
    r"^(?P<name>.+?)\s+mean=\s*(?P<mean>[0-9.eE+-]+)\s*us\s+"
    r"std=\s*(?P<std>[0-9.eE+-]+)\s*us\s+"
    r"p50=\s*(?P<p50>[0-9.eE+-]+)\s*us\s+"
    r"p95=\s*(?P<p95>[0-9.eE+-]+)\s*us",
    re.MULTILINE,
)


def parse_log(path):
    rows = {}
    with open(path) as f:
        for m in PARSE_RE.finditer(f.read()):
            name = m.group("name").strip()
            rows[name] = {
                "mean": float(m.group("mean")),
                "std": float(m.group("std")),
                "p50": float(m.group("p50")),
                "p95": float(m.group("p95")),
            }
    return rows


def collect(results_dir, label, num_runs):
    """For label, parse all runs and return {op: [mean per run]}."""
    per_op = {}
    for r in range(1, num_runs + 1):
        path = os.path.join(results_dir, f"run{r}_{label}.log")
        if not os.path.exists(path):
            continue
        rows = parse_log(path)
        for name, vals in rows.items():
            per_op.setdefault(name, []).append(vals["mean"])
    return per_op


def fmt(mean, std):
    if mean is None:
        return "      -"
    return f"{mean:8.1f}+/-{std:5.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", nargs="?", default="results")
    p.add_argument("--num-runs", type=int, default=5)
    args = p.parse_args()

    rd = args.results_dir
    N = args.num_runs

    chai_micro = collect(rd, "chai_microops", N)
    pt_micro   = collect(rd, "pytorch_microops", N)

    chai_mlp   = collect(rd, "chai_mlp", N)
    pt_mlp     = collect(rd, "pytorch_mlp", N)
    pt_raw_mlp = collect(rd, "pytorch_raw_mlp", N)

    chai_tx        = collect(rd, "chai_transformer", N)
    pt_tx          = collect(rd, "pytorch_transformer", N)
    pt_raw_tx      = collect(rd, "pytorch_raw_transformer", N)
    pt_comp_tx     = collect(rd, "pytorch_compiled_transformer", N)

    def cell(per_op_map, name):
        runs = per_op_map.get(name, [])
        if not runs:
            return (None, None)
        if len(runs) == 1:
            return (runs[0], 0.0)
        return (statistics.mean(runs), statistics.stdev(runs))

    def speedup(a, b):
        """Return b/a (>1 means a is faster)."""
        if a is None or b is None or a[0] is None or b[0] is None or a[0] == 0:
            return None
        return b[0] / a[0]

    print()
    print("=" * 130)
    print(f" ChAI vs PyTorch, across-run aggregated (NUM_RUNS={N})")
    print(f" Each cell: mean of per-run means +/- across-run std (us)")
    print("=" * 130)

    # Microbenchmarks
    print()
    print("--- Microbenchmarks (op latency, us) ---")
    hdr = (f"{'op':<40} | {'ChAI':>15} | {'PyTorch':>15} | {'speedup':>10}")
    print(hdr)
    print("-" * len(hdr))
    names = list(chai_micro.keys())
    for n in pt_micro:
        if n not in names:
            names.append(n)
    for n in names:
        c = cell(chai_micro, n)
        p_ = cell(pt_micro, n)
        sp = speedup(c, p_)
        sp_str = f"{sp:5.2f}x" if sp is not None else "  -"
        print(f"{n:<40} | {fmt(*c):>15} | {fmt(*p_):>15} | {sp_str:>10}")

    # MLP
    print()
    print("--- MLP training (us) ---")
    hdr = (f"{'op':<40} | {'ChAI':>15} | {'PT nn.Mod':>15} | {'PT bare lt':>15} | "
           f"{'sp(nn)':>7} | {'sp(raw)':>7}")
    print(hdr)
    print("-" * len(hdr))
    for n in ("MLP forward only", "MLP training step (fwd+bwd+Adam)"):
        c = cell(chai_mlp, n)
        pn = cell(pt_mlp, n)
        pr = cell(pt_raw_mlp, n)
        sp_n = speedup(c, pn); sp_r = speedup(c, pr)
        sp_n_s = f"{sp_n:.2f}x" if sp_n else "-"
        sp_r_s = f"{sp_r:.2f}x" if sp_r else "-"
        print(f"{n:<40} | {fmt(*c):>15} | {fmt(*pn):>15} | {fmt(*pr):>15} | "
              f"{sp_n_s:>7} | {sp_r_s:>7}")

    # Transformer
    print()
    print("--- Transformer encoder-layer training (us) ---")
    hdr = (f"{'op':<40} | {'ChAI':>15} | {'PT nn.Mod':>15} | {'PT bare lt':>15} | "
           f"{'PT compile':>15} | {'sp(nn)':>7} | {'sp(raw)':>7} | {'sp(cmp)':>7}")
    print(hdr)
    print("-" * len(hdr))
    for n in ("Transformer encoder forward only",
              "Transformer training step (fwd+bwd+Adam)"):
        c = cell(chai_tx, n)
        pn = cell(pt_tx, n)
        pr = cell(pt_raw_tx, n)
        pc = cell(pt_comp_tx, n)
        sp_n = speedup(c, pn); sp_r = speedup(c, pr); sp_c = speedup(c, pc)
        sp_n_s = f"{sp_n:.2f}x" if sp_n else "-"
        sp_r_s = f"{sp_r:.2f}x" if sp_r else "-"
        sp_c_s = f"{sp_c:.2f}x" if sp_c else "-"
        print(f"{n:<40} | {fmt(*c):>15} | {fmt(*pn):>15} | {fmt(*pr):>15} | "
              f"{fmt(*pc):>15} | {sp_n_s:>7} | {sp_r_s:>7} | {sp_c_s:>7}")

    print()
    print("=" * 130)
    print(" Legend: speedup = PT_mean / ChAI_mean   (>1 means ChAI is faster)")
    print("         sp(nn)   : vs PyTorch nn.Module path")
    print("         sp(raw)  : vs PyTorch bare libtorch (no nn.Module)")
    print("         sp(cmp)  : vs PyTorch torch.compile (Inductor)")
    print("=" * 130)


if __name__ == "__main__":
    main()
