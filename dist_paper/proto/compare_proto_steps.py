"""Run-to-run comparison of two prototype per-step CSVs of the same check (proto_ddp_parity.chpl --csvOut).

    python compare_proto_steps.py first.csv second.csv --check "GPT race" --summary-out same.csv

One row: the (rank, step) pairs present in both, how many have the same gradient difference against the reference
(as printed, 17 significant digits) and the same loss, and the largest absolute change of each. A race changes
from run to run; a deterministic difference repeats exactly.
"""

import argparse
import csv
import sys
from pathlib import Path

CHAI_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHAI_ROOT / "benchmarks" / "harness"))
from source_hash import source_hash

COLUMNS = ["first_file", "second_file", "check", "first_job_id", "second_job_id", "rank_steps_in_both",
           "same_grad_rel_diff", "largest_grad_rel_diff_change", "same_loss", "largest_loss_change",
           "summary_source_hash"]


def load(path, check):
    with open(path, newline="") as source:
        return {(int(row["rank"]), int(row["step"])): row for row in csv.DictReader(source) if row["check"] == check}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--check", required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    arguments = parser.parse_args()
    first, second = load(arguments.first, arguments.check), load(arguments.second, arguments.check)
    keys = sorted(set(first) & set(second))
    if not keys:
        raise SystemExit(f"no common (rank, step) rows for check {arguments.check!r}")
    grad_changes = [abs(float(first[key]["grad_rel_diff"]) - float(second[key]["grad_rel_diff"])) for key in keys]
    loss_changes = [abs(float(first[key]["loss"]) - float(second[key]["loss"])) for key in keys]
    row = {"first_file": str(arguments.first), "second_file": str(arguments.second), "check": arguments.check,
           "first_job_id": first[keys[0]]["job_id"], "second_job_id": second[keys[0]]["job_id"],
           "rank_steps_in_both": len(keys),
           "same_grad_rel_diff": sum(1 for key in keys if first[key]["grad_rel_diff"] == second[key]["grad_rel_diff"]),
           "largest_grad_rel_diff_change": f"{max(grad_changes):.6g}",
           "same_loss": sum(1 for key in keys if first[key]["loss"] == second[key]["loss"]),
           "largest_loss_change": f"{max(loss_changes):.6g}", "summary_source_hash": source_hash()}
    with open(arguments.summary_out, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    print(" ".join(f"{column}={row[column]}" for column in COLUMNS if not column.endswith("_file")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
