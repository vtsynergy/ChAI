"""Expands an experiment matrix (matrices/*.json) into an sbatch script with one run_one.py line per run.

    python run_matrix.py matrices/dev_a100_4gpu.json

Writes sbatch/<experiment>.sh and prints the run count and the estimated node-hours. Nothing is submitted.
Order: repetition-major; within a repetition, presets, then GPU counts, then configurations. "order": "abba" (the
default) reverses the configurations on even repetitions to cancel slow drift; "round-robin" keeps A B C D in every
repetition (used for the scaling runs).
The nodes of a run follow from its GPU count and the job's GPUs per node. "cores_per_gpu" sets the thread policy of
the launchers srun-torchrun and chapel-multilocale. "estimate_seconds" ({preset: seconds}) refines the cost estimate.
An optional "preset_gpus" ({preset: [GPU counts]}) limits a preset to its own GPU counts, for example a
strong-scaling preset whose per-GPU batch is the global batch divided by one GPU count.

Every generated job first runs a smoke test: 1 GPU, 5 measured steps, once per distinct program, launcher,
mode and environment in the matrix, into results/<experiment>_smoke.csv. smoke_check.py then requires a valid
row for each; if any is missing or invalid the job exits before the matrix. With "launch_smoke": true, every
configuration also runs its first preset at the job's largest GPU count, so a launch that fails across nodes stops the
job too. With "loss_parity": {"directory": D, "presets": [...], "gpus": N}, every eager configuration then runs the
loss-parity steps from shared weights in D, and loss_parity.py must pass before any timed run. These runs are test A:
without ChAI's fused ops, same linear layer on both sides. ResNet-50 with ChAI's own engine and with Chapel-driven
DDP must pass test C instead (average_check.py). An optional "prologue" (shell lines) runs after these tests and
before the matrix; an optional "epilogue" runs after it.
"""

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

from harness_common import HARNESS_DIR, PYTHON, RESULTS_DIR
from loss_parity import AVERAGE_CHECKED

DEFAULT_ESTIMATE_SECONDS = {"eager": 60, "graphs": 60, "compile": 300}
SMOKE_ESTIMATE_SECONDS = {"eager": 40, "graphs": 40, "compile": 120}
# graph capture needs at least 11 warm-up steps (DDP); the smoke test measures 5
SMOKE_WARMUP = 11
SMOKE_ITERS = 5
JOB_OVERHEAD_SECONDS = 120
AVERAGE_CHECK_SECONDS = 150
PARITY_OPTIONS = {"chai": {"fuse_ops": 0}, "pytorch": {"matmul_linear": 1}}


def expand(matrix):
    defaults = matrix.get("defaults", {})
    runs = []
    for repetition in range(1, matrix["repetitions"] + 1):
        configurations = list(matrix["configurations"])
        if repetition % 2 == 0 and matrix.get("order", "abba") == "abba":
            configurations.reverse()
        for preset in matrix["presets"]:
            for gpus in matrix["gpus"]:
                if gpus not in matrix.get("preset_gpus", {}).get(preset, [gpus]):
                    continue
                for configuration in configurations:
                    if preset in configuration.get("skip_presets", []):
                        continue
                    # parity-only configurations (the PyTorch floor of loss_parity.py) are not timed
                    if configuration.get("parity_only"):
                        continue
                    options = {**defaults.get("options", {}), **configuration.get("options", {})}
                    runs.append({
                        "repetition": repetition, "order_index": len(runs) + 1, "preset": preset, "gpus": gpus,
                        "configuration": configuration, "options": options,
                        "env": configuration.get("env", {}),
                        "warmup": defaults.get("warmup", 20), "iters": defaults.get("iters", 200),
                        "seed": defaults.get("seed", 0),
                        "nodes": run_nodes(matrix, gpus), "cores_per_gpu": matrix.get("cores_per_gpu", 0),
                    })
    return runs


def run_nodes(matrix, gpus):
    nodes = math.ceil(gpus / matrix["slurm"]["gpus_per_node"])
    if nodes > matrix["slurm"]["nodes"]:
        raise SystemExit(f"{gpus} GPUs need {nodes} nodes, the job has {matrix['slurm']['nodes']}")
    return nodes


def parity_runs(matrix):
    """Every eager configuration, parity presets x GPU count of the matrix's loss_parity block, 5 measured steps."""
    block = matrix.get("loss_parity")
    if not block:
        return []
    defaults = matrix.get("defaults", {})
    runs = []
    for preset in block["presets"]:
        for configuration in matrix["configurations"]:
            if configuration["mode"] != "eager":
                continue
            runs.append({
                "repetition": 0, "order_index": len(runs) + 1, "preset": preset, "gpus": block["gpus"],
                "configuration": configuration, "env": configuration.get("env", {}),
                "options": {**defaults.get("options", {}), **configuration.get("options", {}),
                            **PARITY_OPTIONS[configuration["program"]]},
                "warmup": SMOKE_WARMUP, "iters": SMOKE_ITERS, "seed": defaults.get("seed", 0),
                "nodes": run_nodes(matrix, block["gpus"]), "cores_per_gpu": matrix.get("cores_per_gpu", 0),
                "loss_parity": f"{block['directory']}/{preset}",
            })
    return runs


def launch_smoke_runs(matrix, runs, first_index):
    """Every timed configuration once at the job's largest GPU count, 5 measured steps."""
    if not matrix.get("launch_smoke"):
        return []
    largest = max(run["gpus"] for run in runs)
    smoke = []
    for run in runs:
        if run["gpus"] == largest and run["configuration"]["name"] not in {item["configuration"]["name"] for item in smoke}:
            smoke.append({**run, "repetition": 0, "order_index": first_index + len(smoke), "warmup": SMOKE_WARMUP,
                          "iters": SMOKE_ITERS})
    return smoke


def smoke_runs(matrix, runs):
    """One 1-GPU run per distinct (program, launcher, mode, environment), taken from the first run of that kind."""
    smoke = []
    seen = set()
    for run in runs:
        configuration = run["configuration"]
        kind = (configuration["program"], configuration["launcher"], configuration["mode"],
                tuple(sorted(run["env"].items())))
        if kind in seen:
            continue
        seen.add(kind)
        smoke.append({**run, "repetition": 0, "order_index": len(smoke) + 1, "gpus": 1, "nodes": 1,
                      "warmup": SMOKE_WARMUP, "iters": SMOKE_ITERS})
    return smoke + launch_smoke_runs(matrix, runs, len(smoke) + 1)


def run_line(experiment, run, function="run"):
    configuration = run["configuration"]
    mode = configuration["mode"]
    words = [function, "--repetition", run["repetition"], "--order-index", run["order_index"],
             "--configuration", configuration["name"], "--preset", run["preset"], "--gpus", run["gpus"],
             "--program", configuration["program"], "--engine", configuration["engine"],
             "--launcher", configuration["launcher"], "--mode", mode]
    if run["nodes"] != 1:
        words += ["--nodes", run["nodes"]]
    if run["cores_per_gpu"]:
        words += ["--cores-per-gpu", run["cores_per_gpu"]]
    if run.get("loss_parity"):
        words += ["--loss-parity", run["loss_parity"]]
    if configuration.get("compile_mode"):
        words += ["--compile-mode", configuration["compile_mode"]]
    for key, value in run["options"].items():
        words += ["--option", f"{key}={value}"]
    for key, value in run["env"].items():
        words += ["--env", f"{key}={value}"]
    timeout = configuration.get("timeout", 900 if mode == "compile" else 400)
    words += ["--warmup", run["warmup"], "--iters", run["iters"], "--seed", run["seed"], "--timeout", timeout]
    return " ".join(shlex.quote(str(word)) for word in words)


def estimate_seconds(run, matrix):
    configuration = run["configuration"]
    if run["preset"] in matrix.get("estimate_seconds", {}):
        return matrix["estimate_seconds"][run["preset"]]
    return configuration.get("estimate_seconds", DEFAULT_ESTIMATE_SECONDS[configuration["mode"]])


def average_check_engines(parity):
    """The engines that test C judges in this matrix."""
    engines = {run["configuration"]["engine"] for run in parity if (run["preset"], run["configuration"]["engine"]) in AVERAGE_CHECKED}
    return sorted(engines)


def parity_lines(matrix, parity):
    """Shell lines: dump the shared weights, run every setup from them, and stop the job unless the losses match."""
    block = matrix["loss_parity"]
    experiment = matrix["experiment"]
    presets = " ".join(block["presets"])
    lines = [f"# loss parity: {len(parity)} runs at {block['gpus']} GPUs; nothing is timed unless it passes",
             f"{PYTHON} \"$HARNESS/loss_parity.py\" dump --directory {block['directory']} --presets {presets} "
             '|| { echo "=== LOSS PARITY DUMP FAILED: matrix not run $(date -Iseconds) ==="; exit 1; }']
    lines += [run_line(experiment, run, "parity") for run in parity]
    lines += [f"{PYTHON} \"$HARNESS/loss_parity.py\" compare {RESULTS_DIR}/{experiment}_parity.csv "
              f"--job \"${{SLURM_JOB_ID:-local}}\" --expected {len(parity)} --average-check "
              f"--out {RESULTS_DIR}/{experiment}_parity_result.csv "
              '|| { echo "=== LOSS PARITY FAILED: matrix not run $(date -Iseconds) ==="; exit 1; }']
    engines = average_check_engines(parity)
    if engines:
        lines += [f"{PYTHON} \"$HARNESS/average_check.py\" {RESULTS_DIR}/{experiment}_parity.csv "
                  f"--job \"${{SLURM_JOB_ID:-local}}\" --experiment {experiment} --weights {block['directory']}/resnet50 "
                  f"--engines {' '.join(engines)} --nodes {run_nodes(matrix, block['gpus'])} --gpus {block['gpus']} "
                  f"--cores-per-gpu {matrix['cores_per_gpu']} "
                  '|| { echo "=== AVERAGE CHECK FAILED: matrix not run $(date -Iseconds) ==="; exit 1; }']
    return lines + [""]


def sbatch_text(matrix, matrix_path, runs, smoke, parity, total_seconds):
    slurm = matrix["slurm"]
    experiment = matrix["experiment"]
    output_directory = RESULTS_DIR / experiment
    lines = ["#!/bin/bash", f"#SBATCH --partition={slurm['partition']}",
             f"#SBATCH --qos={slurm['qos']}"]
    if slurm.get("exclude"):
        lines.append(f"#SBATCH --exclude={slurm['exclude']}")
    lines += [f"#SBATCH --nodes={slurm['nodes']}", "#SBATCH --ntasks-per-node=1",
              f"#SBATCH --gres=gpu:{slurm['gpu_type']}:{slurm['gpus_per_node']}"]
    if slurm.get("exclusive"):
        lines += ["#SBATCH --exclusive", "#SBATCH --mem=0"]
    else:
        lines += [f"#SBATCH --cpus-per-task={slurm['cpus_per_task']}", f"#SBATCH --mem={slurm['mem']}"]
    lines += [f"#SBATCH --time={slurm['time']}", f"#SBATCH --job-name=h_{experiment}",
              f"#SBATCH --output={output_directory}/job_%j.out",
              f"# Generated by benchmarks/harness/run_matrix.py from {matrix_path.name}: {len(runs)} runs,",
              f"# estimated {total_seconds / 60:.0f} minutes. {matrix.get('description', '')}",
              "set -uo pipefail",
              f"source {HARNESS_DIR}/env_a100.sh",
              f"HARNESS={HARNESS_DIR}",
              f"run() {{ {PYTHON} \"$HARNESS/run_one.py\" --experiment {experiment} \"$@\"; }}",
              f"smoke() {{ {PYTHON} \"$HARNESS/run_one.py\" --experiment {experiment}_smoke \"$@\"; }}",
              f"parity() {{ {PYTHON} \"$HARNESS/run_one.py\" --experiment {experiment}_parity \"$@\"; }}",
              'echo "=== harness ' + experiment + ' job ${SLURM_JOB_ID:-local} on $(hostname) $(date -Iseconds) ==="',
              "nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit --format=csv,noheader", ""]
    # smoke test: a missing or invalid row stops the job before the matrix
    largest_smoke = max(run["gpus"] for run in smoke)
    smoke_gpus = "1 GPU" if largest_smoke == 1 else f"1 and {largest_smoke} GPUs"
    lines += [f"# smoke test: {len(smoke)} runs, {smoke_gpus}, {SMOKE_ITERS} measured steps"]
    lines += [run_line(experiment, run, "smoke") for run in smoke]
    lines += [f"{PYTHON} \"$HARNESS/smoke_check.py\" {RESULTS_DIR}/{experiment}_smoke.csv "
              f"--job \"${{SLURM_JOB_ID:-local}}\" --expected {len(smoke)} --iters {SMOKE_ITERS} "
              '|| { echo "=== SMOKE TEST FAILED: matrix not run $(date -Iseconds) ==="; exit 1; }', ""]
    if parity:
        lines += parity_lines(matrix, parity)
    prologue = matrix.get("prologue", [])
    if prologue:
        lines += ["# prologue from the matrix"] + prologue + [""]
    lines += [run_line(experiment, run) for run in runs]
    # shell lines that run after the timed runs (for example a profiling pass), listed in the matrix
    epilogue = matrix.get("epilogue", [])
    if epilogue:
        lines += ["", "# epilogue from the matrix"] + epilogue
    summary_flag = "" if slurm.get("exclusive") else " --dev"
    lines += ["", f"{PYTHON} \"$HARNESS/summarize.py\"{summary_flag} {RESULTS_DIR}/{experiment}.csv",
              'echo "=== DONE $(date -Iseconds) ==="', ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("matrix")
    arguments = parser.parse_args()
    matrix_path = Path(arguments.matrix).resolve()
    matrix = json.loads(matrix_path.read_text())
    runs = expand(matrix)
    smoke = smoke_runs(matrix, runs)
    parity = parity_runs(matrix)
    smoke_seconds = sum(SMOKE_ESTIMATE_SECONDS[run["configuration"]["mode"]] for run in smoke + parity)
    smoke_seconds += AVERAGE_CHECK_SECONDS if average_check_engines(parity) else 0
    total_seconds = (sum(estimate_seconds(run, matrix) for run in runs) + smoke_seconds
                     + matrix.get("prologue_estimate_seconds", 0) + matrix.get("epilogue_estimate_seconds", 0)
                     + JOB_OVERHEAD_SECONDS)
    sbatch_directory = HARNESS_DIR / "sbatch"
    sbatch_directory.mkdir(exist_ok=True)
    (RESULTS_DIR / matrix["experiment"]).mkdir(parents=True, exist_ok=True)
    sbatch_path = sbatch_directory / f"{matrix['experiment']}.sh"
    sbatch_path.write_text(sbatch_text(matrix, matrix_path, runs, smoke, parity, total_seconds))
    slurm = matrix["slurm"]
    node_hours = slurm["nodes"] * total_seconds / 3600
    share = "whole nodes" if slurm.get("exclusive") else f"{slurm['gpus_per_node']} GPUs per node, shared"
    print(f"wrote {sbatch_path}: {len(runs)} runs after {len(smoke)} smoke runs and {len(parity)} parity runs, "
          f"estimated {total_seconds / 60:.0f} minutes, "
          f"{node_hours:.2f} node-hours estimated ({share}); time limit {slurm['time']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
