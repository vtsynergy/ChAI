"""Gradient parity of every ChAI engine before any timed run.

    python gradient_parity.py --nodes 2 --gpus 16 --cores-per-gpu 16 --experiment launch_smoke_a100_2node

With Adam, a constant factor on the gradients (a sum instead of a mean across ranks) leaves the losses almost
unchanged, so loss parity cannot see it. These tests compare the averaged gradients of every step with those of one
GPU on the whole global batch:
  c10d, native    build/ddp_parity under srun-torchrun
  chapel          dist_paper/proto/build/proto_ddp_parity under Chapel's launcher (chapel-multilocale)
each with and without channels-last and fused ops, started and cleaned up by the code that starts the timed runs.
Writes results/<experiment>_gradient.csv, one row per test and model, with the largest difference.
Exit status 0 only if every test passed, ran on every GPU, and every gradient difference is at most 1e-4.
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

from adapters import build_environment, multilocale_command, srun_torchrun_command
from harness_common import RESULTS_DIR, ROOT, file_sha256
from run_one import job_hosts, probe_nodes, run_with_timeout
from source_hash import source_hash

TOLERANCE = 1e-4
GRADIENT_CHECKS = {"MLP", "MLP small buckets", "ViT", "GPT"}
TORCHRUN_TEST = ROOT / "build" / "ddp_parity"
CHAPEL_TEST_LAUNCHER = ROOT / "dist_paper" / "proto" / "build" / "proto_ddp_parity"
CHAPEL_TEST = ROOT / "dist_paper" / "proto" / "build" / "proto_ddp_parity_real"
OPTIONS = {"plain": ["-sChannelsLast=false", "-sFuseOps=false"], "fused": ["-sChannelsLast=true", "-sFuseOps=true"]}
TESTS = [("c10d", "srun-torchrun"), ("native", "srun-torchrun"), ("chapel", "chapel-multilocale")]
COLUMNS = ["job_id", "engine", "launcher", "options", "nodes", "gpus", "check", "largest_gradient_difference",
           "tolerance", "passed", "exit_code", "program_sha256", "source_hash", "log_path", "log_line"]


def parse_log(log_path):
    """({check: (largest gradient difference, log line)}, ranks in the test's header, whether it printed PASSED)."""
    differences, ranks, passed, check = {}, None, False, None
    for line_number, line in enumerate(open(log_path, errors="replace"), start=1):
        # ddp_parity: "  ok   MLP (0.05 MB buckets, 2 buckets) grad rel diff vs 1-GPU global batch = 3.6e-07  (tol ..."
        match = re.search(r"(?:ok|FAIL) +(\S+)( \(0\.05 MB[^)]*\))? grad rel diff vs 1-GPU global batch = (\S+)", line)
        if match:
            name = match.group(1) + (" small buckets" if match.group(2) else "")
            differences[name] = (float(match.group(3)), line_number)
        # proto_ddp_parity: "ok   MLP small buckets: 2 buckets, ..." and then "      grad rel diff ...: max 2.1e-07, ..."
        match = re.match(r"(?:ok|FAIL) +([^:]+): \d+ buckets", line)
        if match:
            check = match.group(1)
        match = re.match(r" +grad rel diff vs 1-GPU global batch: max ([^,]+),", line)
        if match and check:
            differences[check] = (float(match.group(1)), line_number)
        match = re.search(r"ddp_parity: (\d+) ranks|proto_ddp_parity test=parity .* world=(\d+) ", line)
        if match:
            ranks = int(match.group(1) or match.group(2))
        if re.search(r"\b(DDP PARITY|PROTO DDP) PASSED", line):
            passed = True
    return differences, ranks, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--cores-per-gpu", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=240)
    arguments = parser.parse_args()
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    hosts = job_hosts()[:arguments.nodes]
    if len(hosts) < arguments.nodes:
        raise SystemExit(f"gradient parity needs {arguments.nodes} nodes, the job has {len(hosts)}")
    log_directory = RESULTS_DIR / arguments.experiment
    log_directory.mkdir(parents=True, exist_ok=True)
    sources = source_hash()
    rows, failures = [], 0
    for index, (engine, launcher, option_name) in enumerate(
            (engine, launcher, option_name) for engine, launcher in TESTS for option_name in OPTIONS):
        test_program = CHAPEL_TEST if engine == "chapel" else TORCHRUN_TEST
        run = {"program": "chai", "engine": engine, "launcher": launcher, "mode": "eager", "nodes": arguments.nodes,
               "gpus": arguments.gpus, "hosts": hosts, "timeout": arguments.timeout, "port": 10800 + 2 * index,
               "cores_per_gpu": arguments.cores_per_gpu, "step_name": f"gradient_{index}", "test_program": test_program,
               "node_cores": int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count()))}
        name = f"gradient_{engine}_{option_name}_n{arguments.nodes}_g{arguments.gpus}_{job_id}"
        log_path = log_directory / f"{name}.log"
        if engine == "chapel":
            command = multilocale_command(run, CHAPEL_TEST_LAUNCHER, [
                "-stestName=parity", *OPTIONS[option_name], f"-sTolGrad={TOLERANCE}", f"-sjobId={job_id}",
                f"-ssourceHash={sources}", f"-scsvOut={log_directory / name}.csv"])
        else:
            command = srun_torchrun_command(run, [str(TORCHRUN_TEST)], [
                f"-sEngine={engine}", *OPTIONS[option_name], f"-sTolGrad={TOLERANCE}"])
        exit_code, timed_out = run_with_timeout(run, command, log_path, build_environment(run, os.environ, {}))
        differences, ranks, printed_passed = parse_log(log_path)
        # a process that has ended can stay in nvidia-smi's list for a moment
        for _ in range(4):
            left = [process for record in probe_nodes(hosts) for process in record["gpu_processes"]]
            if not left:
                break
            time.sleep(3)
        problems = []
        if timed_out or exit_code != 0:
            problems.append("timeout" if timed_out else f"exit {exit_code}")
        if not printed_passed:
            problems.append("no PASSED line")
        if ranks != arguments.gpus:
            problems.append(f"{ranks} ranks, expected {arguments.gpus}")
        if set(differences) != GRADIENT_CHECKS:
            problems.append(f"gradient checks found: {sorted(differences)}")
        if left:
            problems.append(f"GPU processes left: {' '.join(left)}")
        # written this way round so that a NaN fails
        problems += [f"{check} {value:.3e} over {TOLERANCE:.0e}" for check, (value, _) in differences.items()
                     if not value <= TOLERANCE]
        failures += 1 if problems else 0
        for check in sorted(GRADIENT_CHECKS):
            value, line_number = differences.get(check, (None, ""))
            rows.append({"job_id": job_id, "engine": engine, "launcher": launcher, "options": option_name,
                         "nodes": arguments.nodes, "gpus": ranks or "", "check": check,
                         "largest_gradient_difference": "" if value is None else f"{value:.6e}",
                         "tolerance": f"{TOLERANCE:.0e}", "passed": int(not problems),
                         "exit_code": "timeout" if timed_out else exit_code, "program_sha256": file_sha256(test_program),
                         "source_hash": sources, "log_path": str(log_path), "log_line": line_number})
        measured = ", ".join(f"{check} {value:.2e}" for check, (value, _) in sorted(differences.items()))
        verdict = f"FAIL ({'; '.join(problems)})" if problems else "OK"
        print(f"GRADIENT PARITY {verdict} {engine} {option_name} on {ranks} GPUs, largest relative differences: "
              f"{measured or 'none'}", flush=True)
    output_path = RESULTS_DIR / f"{arguments.experiment}_gradient.csv"
    is_new = not output_path.exists()
    with open(output_path, "a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output_path}: {failures} of {len(TESTS) * len(OPTIONS)} tests failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
