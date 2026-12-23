#!/usr/bin/env python3
"""Aggregates run_models_sweep.sh logs (run{r}_{tag}_{variant}.log) into a
side-by-side table of ChAI, PyTorch with its default Adam and PyTorch with matched
per-tensor Adam, for forward-only and training-step latency, with speedups.

Usage: summarize_models.py <results_dir> [--num-runs N]
"""
import argparse
import os
import re
import statistics
import sys

FWD_RE = re.compile(r"forward only\s+mean=\s*([0-9.eE+-]+)\s*us")
STEP_RE = re.compile(r"training step.*?mean=\s*([0-9.eE+-]+)\s*us")
VARIANTS = ["chai", "pt_default", "pt_matched"]


def parse(path, rgx):
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    m = rgx.search(txt)
    return float(m.group(1)) if m else None


def collect(results_dir, num_runs):
    tags = set()
    for f in os.listdir(results_dir):
        m = re.match(r"run\d+_(.+)_(chai|pt_default|pt_matched)\.log$", f)
        if m:
            tags.add(m.group(1))
    data = {}
    for tag in sorted(tags):
        data[tag] = {}
        for v in VARIANTS:
            fwds, steps = [], []
            for r in range(1, num_runs + 1):
                p = os.path.join(results_dir, f"run{r}_{tag}_{v}.log")
                fv = parse(p, FWD_RE)
                sv = parse(p, STEP_RE)
                if fv is not None: fwds.append(fv)
                if sv is not None: steps.append(sv)
            data[tag][v] = {
                "fwd": statistics.mean(fwds) if fwds else None,
                "step": statistics.mean(steps) if steps else None,
            }
    return data


def sp(pt, chai):
    if pt is None or chai is None or chai == 0:
        return None
    return pt / chai


def fmt(x):
    return f"{x:9.1f}" if x is not None else "    n/a  "


def fmtx(x):
    return f"{x:5.2f}x" if x is not None else "  n/a "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--num-runs", type=int, default=3)
    args = ap.parse_args()
    data = collect(args.results_dir, args.num_runs)
    if not data:
        print(f"No logs found in {args.results_dir}", file=sys.stderr)
        sys.exit(1)

    for metric in ("fwd", "step"):
        title = "FORWARD ONLY (us)" if metric == "fwd" else "TRAINING STEP fwd+bwd+opt (us)"
        print(f"\n=== {title}, {args.results_dir} ===")
        print(f"{'config':22} {'ChAI':>9} {'PT-fused':>9} {'PT-match':>9} "
              f"{'ChAI/PTfused':>13} {'ChAI/PTmatch':>13}")
        print("-" * 82)
        for tag in sorted(data):
            c = data[tag]["chai"][metric]
            pd = data[tag]["pt_default"][metric]
            pm = data[tag]["pt_matched"][metric]
            print(f"{tag:22} {fmt(c)} {fmt(pd)} {fmt(pm)} "
                  f"{fmtx(sp(pd, c)):>13} {fmtx(sp(pm, c)):>13}")
    print("\n(speedup >1.00x means ChAI faster. PT-fused = torch.optim.Adam default "
          "foreach/fused; PT-match = per-tensor Adam matching ChAI's C++ optimizer.)")


if __name__ == "__main__":
    main()
