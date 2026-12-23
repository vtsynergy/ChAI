"""Summarizes harness CSVs: per configuration, the median and IQR across runs of each run's median step time.

    python summarize.py results/<experiment>.csv [more.csv ...]          # exclusive-node rows only
    python summarize.py --dev results/<experiment>.csv                    # includes shared-node rows, labeled

Every table row cites the CSV file and the line numbers it was computed from (the header is line 1).
"""

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

from harness_common import quantile, read_rows

GROUP_FIELDS = ["preset", "configuration", "world_size", "node_count"]


def line_ranges(line_numbers):
    """[3, 4, 5, 9] -> '3-5,9'"""
    ranges, start, previous = [], None, None
    for number in sorted(line_numbers):
        if start is None:
            start = previous = number
        elif number == previous + 1:
            previous = number
        else:
            ranges.append(f"{start}-{previous}" if previous != start else f"{start}")
            start = previous = number
    if start is not None:
        ranges.append(f"{start}-{previous}" if previous != start else f"{start}")
    return ",".join(ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_paths", nargs="+")
    parser.add_argument("--dev", action="store_true", help="include shared-node rows (exclusive=0)")
    arguments = parser.parse_args()

    groups, failures, excluded = OrderedDict(), [], 0
    for csv_path in arguments.csv_paths:
        for line_number, row in read_rows(csv_path):
            if row["exclusive"] != "1" and not arguments.dev:
                excluded += 1
                continue
            if row["status"] != "ok":
                failures.append((Path(csv_path).name, line_number, row))
                continue
            key = tuple(row[field] for field in GROUP_FIELDS)
            groups.setdefault(key, {"csv": Path(csv_path).name, "rows": []})["rows"].append((line_number, row))

    if arguments.dev:
        print("DEVELOPMENT SUMMARY: includes shared-node rows (exclusive=0). Not for final tables.\n")
    elif excluded:
        print(f"{excluded} shared-node rows excluded (use --dev to include them).\n")
    print("| preset | configuration | GPUs | nodes | runs | median step (ms) | IQR (ms) | IQR % | "
          "min run median (ms) | median throughput | exclusive | source |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, group in groups.items():
        rows = group["rows"]
        medians = sorted(float(row["step_us_median"]) / 1000.0 for _, row in rows)
        throughputs = sorted(float(row["throughput_global"]) for _, row in rows)
        median_step = quantile(medians, 0.5)
        lower, upper = quantile(medians, 0.25), quantile(medians, 0.75)
        exclusive_values = sorted({row["exclusive"] for _, row in rows})
        preset, configuration, world_size, node_count = key
        print(f"| {preset} | {configuration} | {world_size} | {node_count} | {len(rows)} | {median_step:.3f} | "
              f"{lower:.3f} to {upper:.3f} | {100 * (upper - lower) / median_step:.1f} | {medians[0]:.3f} | "
              f"{quantile(throughputs, 0.5):.1f} {rows[0][1]['throughput_unit']} | {'/'.join(exclusive_values)} | "
              f"{group['csv']} lines {line_ranges([number for number, _ in rows])} |")
    if failures:
        print("\nRuns that did not finish:")
        for csv_name, line_number, row in failures:
            print(f"- {csv_name} line {line_number}: {row['configuration']} {row['preset']} "
                  f"status={row['status']} exit={row['exit_code']} log={row['log_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
