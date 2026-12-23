"""One summary row per check of each prototype per-step CSV (proto_ddp_parity.chpl --csvOut).

    python summarize_proto.py results/4gpu_<job>/*.csv --summary-out results/4gpu_<job>/summary.csv

Gradient columns: rank-steps over the tolerance, median, 90th percentile and largest relative difference against
the 1-GPU reference, and the steps at which every rank has the same difference (the all-reduced gradients agree).
CPU placement columns: rank-steps in which the issuer or the backward thread changed core during the step, in
which the issuer shares a core with the backward thread, and in which a gradient hook ran on the issuer's core;
the cores each role used. Files without the per-step columns (bn_losses.csv) are skipped.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

CHAI_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHAI_ROOT / "benchmarks" / "harness"))
from harness_common import quantile
from source_hash import source_hash

CONFIGURATION_COLUMNS = ["job_id", "source_hash", "test", "check", "issuer_placement", "poll_mode", "legacy_signal",
                         "race_delay_max_us", "race_bucket_mb", "race_model_width", "race_local_batch", "seed",
                         "world_size", "locales"]
SUMMARY_COLUMNS = (["file"] + CONFIGURATION_COLUMNS +
                   ["ranks", "steps", "rank_steps", "rank_steps_compared", "rank_steps_over_tolerance",
                    "grad_diff_median", "grad_diff_p90", "grad_diff_max", "steps_identical_across_ranks",
                    "issue_lag_ms_median", "issue_lag_ms_max", "backward_ms_median", "join_return_ms_median",
                    "join_return_ms_max", "rank_steps_issuer_moved", "rank_steps_backward_moved",
                    "rank_steps_issuer_on_backward_cpu", "rank_steps_hooks_on_issuer_cpu", "issuer_cpus",
                    "backward_cpus", "hook_cpus", "tolerance", "summary_source_hash"])


def cores(values):
    return " ".join(str(value) for value in sorted({int(value) for value in values}))


def summarize(path, rows, tolerance, hash_value):
    by_step = defaultdict(list)
    for row in rows:
        by_step[int(row["step"])].append(float(row["grad_rel_diff"]))
    differences = sorted(float(row["grad_rel_diff"]) for row in rows if float(row["grad_rel_diff"]) >= 0)
    lags = sorted(float(row["largest_issue_lag_ms"]) for row in rows)
    backward = sorted(float(row["backward_ms"]) for row in rows)
    join_return = sorted(float(row["join_return_ms"]) for row in rows)
    # a column the CSV lacks (for example seed) stays empty
    summary = {column: rows[0].get(column, "") for column in CONFIGURATION_COLUMNS}
    summary.update({
        "file": str(path),
        "ranks": len({row["rank"] for row in rows}),
        "steps": len(by_step),
        "rank_steps": len(rows),
        "rank_steps_compared": len(differences),
        "rank_steps_over_tolerance": sum(1 for value in differences if not value <= tolerance),
        "grad_diff_median": f"{quantile(differences, 0.5):.6g}" if differences else "",
        "grad_diff_p90": f"{quantile(differences, 0.9):.6g}" if differences else "",
        "grad_diff_max": f"{differences[-1]:.6g}" if differences else "",
        "steps_identical_across_ranks": (sum(1 for values in by_step.values() if len(set(values)) == 1)
                                         if differences else ""),
        "issue_lag_ms_median": f"{quantile(lags, 0.5):.6g}",
        "issue_lag_ms_max": f"{lags[-1]:.6g}",
        "backward_ms_median": f"{quantile(backward, 0.5):.6g}",
        "join_return_ms_median": f"{quantile(join_return, 0.5):.6g}",
        "join_return_ms_max": f"{join_return[-1]:.6g}",
        "rank_steps_issuer_moved": sum(1 for row in rows if row["issuer_cpu_before"] != row["issuer_cpu_after"]),
        "rank_steps_backward_moved": sum(1 for row in rows if row["backward_cpu_start"] != row["backward_cpu_end"]),
        "rank_steps_issuer_on_backward_cpu": sum(
            1 for row in rows if {row["issuer_cpu_before"], row["issuer_cpu_after"]}
            & {row["backward_cpu_start"], row["backward_cpu_end"]}),
        "rank_steps_hooks_on_issuer_cpu": sum(1 for row in rows if int(row["hooks_on_issuer_cpu"]) > 0),
        "issuer_cpus": cores([row["issuer_cpu_before"] for row in rows] + [row["issuer_cpu_after"] for row in rows]),
        "backward_cpus": cores([row["backward_cpu_start"] for row in rows] + [row["backward_cpu_end"] for row in rows]),
        "hook_cpus": cores([row["hook_cpu_lowest"] for row in rows] + [row["hook_cpu_highest"] for row in rows]),
        "tolerance": tolerance,
        "summary_source_hash": hash_value,
    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_files", nargs="+", type=Path)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    arguments = parser.parse_args()
    hash_value = source_hash()
    summaries = []
    for path in arguments.csv_files:
        with open(path, newline="") as source:
            rows = list(csv.DictReader(source))
        if not rows or "grad_rel_diff" not in rows[0]:
            continue
        checks = defaultdict(list)
        for row in rows:
            checks[row["check"]].append(row)
        for check_rows in checks.values():
            summaries.append(summarize(path, check_rows, arguments.tolerance, hash_value))
    with open(arguments.summary_out, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summaries)
    for line_number, summary in enumerate(summaries, start=2):
        print(line_number, Path(summary["file"]).name, summary["check"],
              "over", summary["rank_steps_over_tolerance"], "of", summary["rank_steps_compared"],
              "median", summary["grad_diff_median"], "max", summary["grad_diff_max"],
              "identical steps", summary["steps_identical_across_ranks"], "of", summary["steps"],
              "join", summary["join_return_ms_median"], summary["join_return_ms_max"],
              "moved", summary["rank_steps_issuer_moved"], summary["rank_steps_backward_moved"],
              "shared", summary["rank_steps_issuer_on_backward_cpu"], "hooks", summary["rank_steps_hooks_on_issuer_cpu"],
              "cpus", summary["issuer_cpus"], "|", summary["backward_cpus"], "|", summary["hook_cpus"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
