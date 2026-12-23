"""Scaling tables: absolute throughput next to efficiency, per model, setup and GPU count.

    python scaling_table.py results/<1-node>.csv results/<2-node>.csv ... [--out results/<name>_scaling.csv]

Efficiency, per setup: E(N) = T(1) / (N x T(N)), where T is the time for a fixed amount of work. In both kinds of
scaling this equals throughput(N) / (N x throughput(1)), each the median over runs of the run's throughput.
  weak scaling     preset <model> at every GPU count (same batch per GPU)
  strong scaling   preset <model>_strong<N> at N GPUs; at 8 GPUs the weak preset has the same global batch
A number from fewer than 5 runs (at N or at 1 GPU) is labeled indicative. Exclusive-node rows with status ok only.
Every table row cites the CSV lines it was computed from.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

from harness_common import quantile, read_rows
from summarize import line_ranges

WEAK_PRESETS = {"resnet50", "gpt85m", "bertbase"}
STRONG_GPUS_OF_WEAK_PRESET = 8
REQUIRED_RUNS = 5
NOTE = ("Efficiency compares a setup with its own 1-GPU run: a setup with a shorter 1-GPU step gets a lower efficiency "
        "for the same multi-GPU step, so efficiency alone does not compare engines. Compare throughput.")


def points_of(preset, gpus):
    """The (model, kind) curves a run belongs to."""
    if preset in WEAK_PRESETS:
        return [(preset, "weak")] + ([(preset, "strong")] if gpus == STRONG_GPUS_OF_WEAK_PRESET else [])
    match = re.fullmatch(r"(\w+?)_strong(\d+)", preset)
    return [(match.group(1), "strong")] if match and int(match.group(2)) == gpus else []


def source(runs):
    by_csv = {}
    for csv_name, line_number, _ in runs:
        by_csv.setdefault(csv_name, []).append(line_number)
    return "; ".join(f"{csv_name} lines {line_ranges(numbers)}" for csv_name, numbers in by_csv.items())


def throughputs(runs):
    return sorted(float(row["throughput_global"]) for _, _, row in runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_paths", nargs="+")
    parser.add_argument("--out", default="")
    arguments = parser.parse_args()

    curves, left_out = {}, 0
    for csv_path in arguments.csv_paths:
        for line_number, row in read_rows(csv_path):
            if row["status"] != "ok" or row["exclusive"] != "1":
                left_out += 1
                continue
            gpus = int(row["world_size"])
            for model, kind in points_of(row["preset"], gpus):
                points = curves.setdefault((kind, model, row["mode"]), {})
                points.setdefault((gpus, row["configuration"]), []).append((Path(csv_path).name, line_number, row))

    table = []
    for (kind, model, mode), points in sorted(curves.items()):
        print(f"\n## {model}, {kind} scaling, {mode}\n")
        print("| GPUs | setup | runs | throughput | IQR | step ms | efficiency | label | source |")
        print("|---|---|---|---|---|---|---|---|---|")
        for (gpus, configuration), runs in sorted(points.items()):
            values = throughputs(runs)
            median = quantile(values, 0.5)
            step_ms = quantile(sorted(float(row["step_us_median"]) / 1000 for _, _, row in runs), 0.5)
            unit = runs[0][2]["throughput_unit"]
            base_runs = points.get((1, configuration), [])
            efficiency = median / (gpus * quantile(throughputs(base_runs), 0.5)) if base_runs else None
            fewest = min(len(runs), len(base_runs)) if base_runs else len(runs)
            label = "" if fewest >= REQUIRED_RUNS else "indicative"
            efficiency_text = f"{efficiency:.3f}" if base_runs else "no 1-GPU run"
            citation = source(runs) + (f"; 1 GPU: {source(base_runs)}" if base_runs and gpus > 1 else "")
            print(f"| {gpus} | {configuration} | {len(runs)} | {median:.1f} {unit} | {quantile(values, 0.25):.1f} to "
                  f"{quantile(values, 0.75):.1f} | {step_ms:.3f} | {efficiency_text} | {label} | {citation} |")
            table.append({"scaling": kind, "model": model, "mode": mode, "gpus": gpus, "configuration": configuration,
                          "runs": len(runs), "throughput_median": f"{median:.3f}",
                          "throughput_p25": f"{quantile(values, 0.25):.3f}",
                          "throughput_p75": f"{quantile(values, 0.75):.3f}", "throughput_unit": unit,
                          "step_ms_median": f"{step_ms:.4f}",
                          "efficiency": f"{efficiency:.4f}" if base_runs else "", "label": label,
                          "source": citation})
    print(f"\n{NOTE}")
    if left_out:
        print(f"{left_out} rows left out (failed, or not on exclusive nodes).")
    if arguments.out and table:
        with open(arguments.out, "w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"wrote {arguments.out}")
    return 0 if table else 1


if __name__ == "__main__":
    sys.exit(main())
