"""Checks the smoke-test rows of one job before its matrix runs (run_matrix.py puts the call in every sbatch).

    python smoke_check.py results/<experiment>_smoke.csv --job JOB --expected 5 --iters 5

Exit status 0 only if the job wrote the expected number of rows and every row is valid:
status ok, the measured columns and the provenance columns filled, a 40-hex libtorch commit, a 16-hex source hash,
a known Chapel version for ChAI rows, a per-step CSV with one row per measured step, and one physical line per CSV row.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

REQUIRED_COLUMNS = ["step_us_median", "throughput_global", "throughput_unit", "param_count", "world_size",
                    "libtorch_version", "libtorch_cuda_path", "nccl_version", "cudnn_version", "gpu_model",
                    "driver_version", "exclusive", "program_sha256", "source_hash"]


def core_count(cores):
    """'0-15,32' -> 17"""
    total = 0
    for part in cores.split(","):
        first, _, last = part.partition("-")
        total += int(last or first) - int(first) + 1
    return total


def binding_problems(row):
    """Every process bound to its own cores, the thread caps as set, telemetry from every node of the run."""
    problems = []
    nodes, gpus, cores_per_gpu = int(row["node_count"]), int(row["total_gpus"]), int(row["cores_per_gpu"])
    processes = nodes if row["launcher"] == "chapel-multilocale" else gpus
    cores_per_process = cores_per_gpu * gpus // processes
    bindings = [binding for binding in row["cpu_binding"].split(";") if binding]
    if len(bindings) != processes:
        problems.append(f"{len(bindings)} bound processes, expected {processes}")
    if any(core_count(binding.split("=")[1]) != cores_per_process for binding in bindings):
        problems.append(f"a process is not bound to {cores_per_process} cores: {row['cpu_binding']}")
    if row.get("program") == "chai" and row.get("chapel_threads") != str(cores_per_process):
        problems.append(f"{row.get('chapel_threads')} Chapel threads, expected {cores_per_process}")
    if row.get("libtorch_threads") != "1":
        problems.append(f"{row.get('libtorch_threads')} libtorch threads, expected 1")
    if row.get("world_size") != row["total_gpus"]:
        problems.append(f"world size {row.get('world_size')}, expected {row['total_gpus']}")
    for column in ("sm_clock_start_mhz", "sm_clock_end_mhz"):
        if len([part for part in row[column].split("|") if part]) != nodes:
            problems.append(f"{column} not from all {nodes} nodes")
    return problems


def row_problems(row, iters):
    problems = []
    if row["status"] != "ok":
        problems.append(f"status={row['status']} exit={row['exit_code']} (log {row['log_path']})")
    for column in REQUIRED_COLUMNS:
        if not row.get(column):
            problems.append(f"{column} empty")
    if not re.fullmatch(r"[0-9a-f]{40}", row.get("libtorch_git", "")):
        problems.append(f"libtorch_git not a commit: {row.get('libtorch_git', '')[:50]!r}")
    if not re.fullmatch(r"[0-9a-f]{16}", row.get("source_hash", "")):
        problems.append(f"source_hash not 16 hex: {row.get('source_hash', '')[:30]!r}")
    # libtorch's defaults in every setup: FP32 matmuls, TF32 convolutions
    if (row.get("tf32_matmul"), row.get("tf32_cudnn")) != ("0", "1"):
        problems.append(f"TF32 flags matmul={row.get('tf32_matmul')!r} cudnn={row.get('tf32_cudnn')!r}, expected 0 and 1")
    if row.get("gpu_processes_after") != "0":
        problems.append(f"{row.get('gpu_processes_after') or 'unknown'} GPU processes left after the run")
    if row.get("cores_per_gpu"):
        problems += binding_problems(row)
    if row.get("program") == "chai" and row.get("chapel_version", "unknown") in ("", "unknown"):
        problems.append("chapel_version unknown")
    step_csv_path = Path(row.get("step_csv_path", ""))
    if not step_csv_path.is_file():
        problems.append(f"per-step CSV missing: {step_csv_path}")
    else:
        with open(step_csv_path, newline="") as step_csv:
            step_count = len(list(csv.DictReader(step_csv)))
        if step_count != iters:
            problems.append(f"per-step CSV has {step_count} rows, expected {iters}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path")
    parser.add_argument("--job", required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--iters", type=int, required=True)
    arguments = parser.parse_args()
    csv_path = Path(arguments.csv_path)
    if not csv_path.is_file():
        print(f"SMOKE: {csv_path} missing: no smoke row was written")
        return 1
    with open(csv_path, newline="") as source:
        physical_lines = sum(1 for _ in source)
    with open(csv_path, newline="") as source:
        all_rows = list(csv.DictReader(source))
    failures = 0
    if physical_lines != len(all_rows) + 1:
        print(f"SMOKE: {csv_path} has {physical_lines} lines for {len(all_rows)} rows (a multi-line value)")
        failures += 1
    rows = [row for row in all_rows if row["job_id"] == arguments.job]
    if len(rows) != arguments.expected:
        print(f"SMOKE: job {arguments.job} wrote {len(rows)} rows, expected {arguments.expected}")
        failures += 1
    for row in rows:
        problems = row_problems(row, arguments.iters)
        label = f"{row['program']} {row['launcher']} {row['mode']} {row['configuration']}"
        if problems:
            failures += 1
            print(f"SMOKE FAIL {label}: " + "; ".join(problems))
        else:
            median_milliseconds = float(row["step_us_median"]) / 1000
            print(f"SMOKE OK   {label}: median {median_milliseconds:.3f} ms on {row['world_size']} GPU(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
