"""Reads a scaling smoke CSV and answers two questions.

    python scale_smoke_report.py results/scale_smoke_a100_1node.csv [--tripwire-seconds 90]

1. Strong scaling: per model, the smallest GPU count at which every configuration ran the strong-scaling global
   batch (presets <model>_strong<g>; the weak preset at 8 GPUs has the same global batch).
2. Per-run wall time (launch, NCCL setup, warm-up and measured steps) at every model and GPU count; each point whose
   slowest configuration exceeds the tripwire is flagged. The tripwire is for cost reporting only
   (the full matrix runs 200 timed steps everywhere).
Every number is printed with the CSV line it came from. Writes <csv stem>_report.csv next to the input.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

from harness_common import read_rows

WEAK_PRESETS = {"resnet50", "gpt85m", "bertbase"}


def model_and_gpus(preset):
    match = re.fullmatch(r"(\w+?)_strong(\d+)", preset)
    if match:
        return match.group(1), int(match.group(2))
    return (preset, 8) if preset in WEAK_PRESETS else (None, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path")
    parser.add_argument("--tripwire-seconds", type=float, default=90.0)
    arguments = parser.parse_args()
    csv_name = Path(arguments.csv_path).name
    cells = {}
    for line_number, row in read_rows(arguments.csv_path):
        model, gpus = model_and_gpus(row["preset"])
        if model is None:
            continue
        cells.setdefault((model, gpus), []).append((line_number, row))

    report_rows = []
    points = []
    for model in sorted({model for model, _ in cells}):
        print(f"\n## {model}")
        print("| GPUs | per-GPU batch | configuration | status | peak allocated MiB | median step ms | wall s | line |")
        print("|---|---|---|---|---|---|---|---|")
        smallest_fit = None
        for gpus in sorted(gpus for cell_model, gpus in cells if cell_model == model):
            all_ok = True
            slowest = max(cells[(model, gpus)], key=lambda item: float(item[1]["wall_seconds"]))
            points.append((model, gpus, *slowest))
            for line_number, row in cells[(model, gpus)]:
                ok = row["status"] == "ok"
                all_ok = all_ok and ok
                step_ms = f"{float(row['step_us_median']) / 1000:.2f}" if ok and row["step_us_median"] else ""
                print(f"| {gpus} | {row['per_gpu_batch']} | {row['configuration']} | {row['status']} | "
                      f"{row['peak_allocated_mib']} | {step_ms} | {float(row['wall_seconds']):.1f} | {line_number} |")
                report_rows.append({"model": model, "gpus": gpus, "preset": row["preset"],
                                    "configuration": row["configuration"], "status": row["status"],
                                    "per_gpu_batch": row["per_gpu_batch"],
                                    "peak_allocated_mib": row["peak_allocated_mib"], "step_ms_median": step_ms,
                                    "wall_seconds": row["wall_seconds"],
                                    "over_tripwire": int(float(row["wall_seconds"]) > arguments.tripwire_seconds),
                                    "csv": csv_name, "line": line_number})
            if all_ok and smallest_fit is None:
                smallest_fit = gpus
        print(f"\nsmallest GPU count holding the strong-scaling global batch, all configurations: {smallest_fit}")

    print(f"\n## Slowest run of every point, against the {arguments.tripwire_seconds:.0f} s tripwire (cost reporting)")
    print("| model | GPUs | wall s | configuration | over tripwire | line |")
    print("|---|---|---|---|---|---|")
    for model, gpus, line_number, row in points:
        over = float(row["wall_seconds"]) > arguments.tripwire_seconds
        print(f"| {model} | {gpus} | {float(row['wall_seconds']):.1f} | {row['configuration']} | "
              f"{'yes' if over else 'no'} | {line_number} |")

    output_path = Path(arguments.csv_path).with_name(Path(arguments.csv_path).stem + "_report.csv")
    with open(output_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]) if report_rows else ["model"])
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"\nwrote {output_path}")
    tripped = [f"{model} at {gpus} GPU" + ("s" if gpus > 1 else "") for model, gpus, _, row in points
               if float(row["wall_seconds"]) > arguments.tripwire_seconds]
    if tripped:
        print(f"TRIPWIRE (cost reporting): {len(tripped)} of {len(points)} points exceed it: {', '.join(tripped)}")
    else:
        print(f"TRIPWIRE (cost reporting): none of the {len(points)} points exceeds it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
