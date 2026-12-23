#!/usr/bin/env python3
"""Summarize the GPT parameter-count sweep: throughput (training-step tok/s) and
step latency vs #parameters, ChAI vs PyTorch (matched per-tensor Adam).
Usage: summarize_param_sweep.py <results_paramsweep_<arch>> [--num-runs N]"""
import argparse
import os
import re
import statistics

TAGS = ["p01_1M", "p02_3M", "p03_25M", "p04_85M", "p05_200M", "p06_400M"]
THR_RE = re.compile(r"throughput:\s*train=\s*([0-9.]+)\s*tok/s")
STEP_RE = re.compile(r"training step.*?mean=\s*([0-9.]+)\s*us")
PARAM_RE = re.compile(r"params=\d+\s*\(([0-9]+)\s*scalars\)")


def grab(path, rgx):
    if not os.path.exists(path):
        return None
    m = rgx.search(open(path, errors="ignore").read())
    return float(m.group(1)) if m else None


def collect(d, tag, side, nrun, rgx):
    vals = []
    for r in range(1, nrun + 1):
        v = grab(os.path.join(d, f"run{r}_{tag}_{side}.log"), rgx)
        if v is not None:
            vals.append(v)
    return statistics.mean(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--num-runs", type=int, default=3)
    args = ap.parse_args()
    d, n = args.dir, args.num_runs
    print(f"\n=== GPT parameter-count sweep, {d} (batch16, seq256; matched per-tensor Adam) ===")
    print(f"{'#params':>9} | {'ChAI tok/s':>11} {'PyTorch tok/s':>13} {'ChAI/PT':>8} | "
          f"{'ChAI step us':>12} {'PT step us':>11}")
    print("-" * 78)
    for tag in TAGS:
        params = None
        for r in range(1, n + 1):
            params = grab(os.path.join(d, f"run{r}_{tag}_pt.log"), PARAM_RE) or params
        cthr = collect(d, tag, "chai", n, THR_RE)
        pthr = collect(d, tag, "pt", n, THR_RE)
        cstep = collect(d, tag, "chai", n, STEP_RE)
        pstep = collect(d, tag, "pt", n, STEP_RE)
        if cthr is None and pthr is None:
            continue
        pm = f"{params/1e6:7.1f}M" if params else "    n/a"
        ratio = f"{cthr/pthr:6.3f}x" if (cthr and pthr) else "   n/a"
        cs = f"{cthr:11.0f}" if cthr else "        n/a"
        ps = f"{pthr:13.0f}" if pthr else "          n/a"
        cu = f"{cstep:12.0f}" if cstep else "         n/a"
        pu = f"{pstep:11.0f}" if pstep else "        n/a"
        print(f"{pm:>9} | {cs} {ps} {ratio:>8} | {cu} {pu}")
    print("\n(ratio >1 = ChAI faster. Expect ChAI's edge largest at small param counts,")
    print(" converging toward parity as the model grows and GPU kernels dominate.)")


if __name__ == "__main__":
    main()
