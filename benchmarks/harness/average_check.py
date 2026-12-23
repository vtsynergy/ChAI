"""Test C: the gradient average of ResNet-50 with ChAI's own engine and with Chapel-driven DDP.
loss_parity.py cannot judge these two, because a correct average can fail it.

    python average_check.py results/<experiment>_parity.csv --job ID --experiment NAME --weights DIR --engines native chapel
                            --nodes 2 --gpus 16 --cores-per-gpu 16

Runs dist_paper/parity_diag/engine_average (ChAI's own engine, 10 steps from the weights in DIR) and requires:
1. at every step, no element of the averaged gradients beyond rounding, and the same average on every rank;
2. the losses of the job's runs with these engines, in the test A CSV, equal those of 1 to every printed digit.
   This shows that the check did not change the training and that Chapel-driven DDP averages the same way.
Writes results/<experiment>_average.csv, one row per step. Exit status 0 only if both hold. No timings.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from adapters import build_environment, chai_arguments, srun_torchrun_command
from harness_common import HARNESS_DIR, RESULTS_DIR, ROOT, file_sha256, read_rows
from run_one import job_hosts, probe_nodes, run_with_timeout
from source_hash import source_hash

PRESET = "resnet50"
PROGRAM = ROOT / "dist_paper" / "parity_diag" / "build" / "engine_average"
# the options of test A
OPTIONS = {"channels_last": 1, "fuse_ops": 0, "adam_mode": "fused"}
PORT = 10820
COLUMNS = ["job_id", "nodes", "gpus", "step", "loss_mean", "native_loss_mean", "chapel_loss_mean", "elements",
           "beyond_rounding", "not_nearest", "relative_error", "rank_difference", "passed", "program_sha256", "source_hash",
           "log_path"]


def read_csv(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="") as source:
        return list(csv.DictReader(source))


def engine_losses(csv_path, job_id, gpus, engine):
    """The losses that the job's only run of PRESET with this engine printed, as text; None if it has no such run."""
    rows = [row for _, row in read_rows(csv_path) if row["job_id"] == job_id and row["preset"] == PRESET
            and row["engine"] == engine and row["world_size"] == str(gpus) and row["status"] == "ok"]
    if len(rows) != 1 or not rows[0]["loss_csv_path"]:
        return None
    return [line["loss_mean"] for line in read_csv(rows[0]["loss_csv_path"])] or None


def ranks_of(log_path):
    """The number of ranks in the last line of engine_average; None if it did not get there."""
    for line in open(log_path, errors="replace"):
        match = re.match(rf"ENGINE AVERAGE DONE {PRESET} average=engine ranks=(\d+) FuseOps=false ChannelsLast=true", line)
        if match:
            return int(match.group(1))
    return None


def step_is_right(row):
    """Part 1 at one step. Written so that a NaN fails."""
    return int(row["elements"]) > 0 and int(row["beyond_rounding"]) == 0 and float(row["rank_difference"]) == 0.0


def problems_of(average_rows, ranks, gpus, losses):
    """What fails, as text. losses: {engine: its losses as printed, or None}."""
    problems = []
    if ranks != gpus:
        problems.append(f"engine_average finished on {ranks} ranks, expected {gpus}")
    if not average_rows:
        return problems + ["engine_average wrote no steps"]
    wrong = [row["step"] for row in average_rows if not step_is_right(row)]
    if wrong:
        problems.append(f"A BUG IN THE AVERAGE: beyond rounding, or not the same on every rank, at steps {' '.join(wrong)}")
    checked_losses = [row["loss_mean"] for row in average_rows]
    for engine, engine_values in losses.items():
        if engine_values is None:
            problems.append(f"no single valid run of engine {engine} in the job's test A")
        elif engine_values != checked_losses:
            steps = [step for step, pair in enumerate(zip(engine_values, checked_losses)) if pair[0] != pair[1]]
            meaning = ("the check changed the training, or it is not repeatable" if engine == "native"
                       else "check the average of Chapel-driven DDP directly before concluding anything")
            problems.append(f"the losses of engine {engine} differ from the checked ones ({len(engine_values)} and "
                            f"{len(checked_losses)} steps, different at {steps}): {meaning}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path")
    parser.add_argument("--job", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--weights", required=True, help="the dump of loss_parity.py for resnet50")
    parser.add_argument("--engines", nargs="+", required=True, choices=["native", "chapel"])
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--cores-per-gpu", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=400)
    arguments = parser.parse_args()
    hosts = job_hosts()[:arguments.nodes]
    if len(hosts) < arguments.nodes:
        raise SystemExit(f"average check needs {arguments.nodes} nodes, the job has {len(hosts)}")
    directory = RESULTS_DIR / arguments.experiment
    directory.mkdir(parents=True, exist_ok=True)
    name = f"average_native_n{arguments.nodes}_g{arguments.gpus}_{arguments.job}"
    log_path, steps_path = directory / f"{name}.log", directory / f"{name}.csv"
    run = {"program": "chai", "engine": "native", "launcher": "srun-torchrun", "mode": "eager", "nodes": arguments.nodes,
           "gpus": arguments.gpus, "hosts": hosts, "timeout": arguments.timeout, "port": PORT,
           "cores_per_gpu": arguments.cores_per_gpu, "step_name": "average_check", "test_program": PROGRAM,
           "node_cores": int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count())), "warmup": 0, "iters": 0, "seed": 0,
           "model_fields": json.loads((HARNESS_DIR / "presets.json").read_text())[PRESET],
           "options": {**OPTIONS, "init_dir": arguments.weights}}
    # engine_average writes no harness row and no step times, so those two flags have no value and are left out
    program_arguments = [flag for flag in chai_arguments(run, "", "") if not flag.endswith("=")]
    program_arguments += ["-sAverage=engine", f"-sOutCsv={steps_path}"]
    command = srun_torchrun_command(run, [str(PROGRAM)], program_arguments)
    exit_code, timed_out = run_with_timeout(run, command, log_path, build_environment(run, os.environ, {}))
    # a process that has ended can stay in nvidia-smi's list for a moment
    for _ in range(4):
        left = [process for record in probe_nodes(hosts) for process in record["gpu_processes"]]
        if not left:
            break
        time.sleep(3)

    average_rows, ranks = read_csv(steps_path), ranks_of(log_path)
    losses = {engine: engine_losses(arguments.csv_path, arguments.job, arguments.gpus, engine)
              for engine in arguments.engines}
    problems = problems_of(average_rows, ranks, arguments.gpus, losses)
    if timed_out or exit_code != 0:
        problems.insert(0, "timeout" if timed_out else f"exit {exit_code}")
    if left:
        problems.append(f"GPU processes left: {' '.join(left)}")

    output_path = RESULTS_DIR / f"{arguments.experiment}_average.csv"
    is_new = not output_path.exists()
    program_hash, sources = file_sha256(PROGRAM), source_hash()
    with open(output_path, "a", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        for step, row in enumerate(average_rows):
            printed = {f"{engine}_loss_mean": values[step] for engine, values in losses.items() if values and step < len(values)}
            writer.writerow({**row, **printed, "job_id": arguments.job, "nodes": arguments.nodes, "gpus": ranks or "",
                             "passed": int(step_is_right(row) and len(printed) == len(losses)
                                           and set(printed.values()) == {row["loss_mean"]}),
                             "program_sha256": program_hash, "source_hash": sources, "log_path": str(log_path)})
    beyond = sum(int(row["beyond_rounding"]) for row in average_rows)
    print(f"AVERAGE CHECK {'FAIL (' + '; '.join(problems) + ')' if problems else 'OK'} {PRESET} on {ranks} GPUs: {beyond} elements "
          f"beyond rounding in {len(average_rows)} steps; losses compared with: {', '.join(arguments.engines)} "
          f"({output_path.name})", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
