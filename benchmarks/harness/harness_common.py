"""Shared pieces of the harness: paths, CSV schema, statistics."""

import os
import csv
import fcntl
import hashlib
from pathlib import Path

ROOT = Path(os.environ["CHAI_ROOT"])
HARNESS_DIR = ROOT / "benchmarks" / "harness"
RESULTS_DIR = HARNESS_DIR / "results"
PYTHON = Path(os.environ["CHAI_VENV"]) / "bin" / "python"
TORCHRUN = Path(os.environ["CHAI_VENV"]) / "bin" / "torchrun"

# columns the harness fills, before the program's own columns
HARNESS_COLUMNS = [
    "experiment", "run_id", "repetition", "order_index", "status", "exit_code",
    "configuration", "preset", "launcher",
    "job_id", "node_list", "node_count", "total_gpus", "gpus_per_node", "node_total_gpus",
    "exclusive", "oversubscribe", "gpu_processes_before", "gpu_processes_after",
    "gpu_model", "driver_version",
    "sm_clock_start_mhz", "sm_clock_end_mhz", "power_start_w", "power_end_w",
    "temperature_start_c", "temperature_end_c",
    "chapel_version", "chapel_about_sha256", "program_sha256", "source_hash",
    "chpl_rt_num_threads_per_locale", "omp_num_threads", "qt_affinity", "cores_per_gpu", "cpu_binding", "extra_env",
    "start_time", "end_time", "wall_seconds", "log_path", "step_csv_path", "command",
]

# columns each training program writes itself (one header and one row, --csv-out / -sCsvOut)
PROGRAM_COLUMNS = [
    "program", "engine", "launch", "mode", "compile_mode", "compile_options", "model",
    "world_size", "per_gpu_batch", "seq_len", "precision", "strategy",
    "channels_last", "fuse_ops", "adam_mode", "bucket_cap_mb", "static_graph", "grad_as_bucket_view",
    "warmup", "iters", "seed", "param_count", "param_tensors", "buckets",
    "step_us_median", "step_us_p25", "step_us_p75", "step_us_min", "step_us_max", "step_us_mean", "step_us_std",
    "throughput_global", "throughput_per_gpu", "throughput_unit",
    "peak_allocated_mib", "peak_reserved_mib",
    "libtorch_version", "libtorch_git", "nccl_version", "cudnn_version", "cuda_runtime_version",
    "libtorch_cuda_path",
    "tf32_matmul", "tf32_cudnn", "chapel_threads", "libtorch_threads",
    "first_step_us_1", "first_step_us_2", "first_step_us_3", "loss_csv_path",
]

ALL_COLUMNS = HARNESS_COLUMNS + PROGRAM_COLUMNS


def quantile(sorted_values, fraction):
    """Linear interpolation between order statistics (numpy's default); input sorted ascending."""
    last_index = len(sorted_values) - 1
    position = last_index * fraction
    lower_index = int(position)
    upper_index = min(lower_index + 1, last_index)
    weight = position - lower_index
    return sorted_values[lower_index] + weight * (sorted_values[upper_index] - sorted_values[lower_index])


def file_sha256(path, length=16):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


def text_sha256(text, length=16):
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def single_line(value):
    return " ".join(str(value).split()) if isinstance(value, str) and ("\n" in value or "\r" in value) else value


def append_row(csv_path, row):
    """Appends one row under an exclusive lock; writes the header first if the file is new."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = csv_path.with_suffix(".lock")
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        is_new = not csv_path.exists() or csv_path.stat().st_size == 0
        if not is_new:
            with open(csv_path, newline="") as existing:
                existing_header = next(csv.reader(existing))
            if existing_header != ALL_COLUMNS:
                raise SystemExit(f"{csv_path}: header differs from the current schema; use a new experiment name")
        with open(csv_path, "a", newline="") as output:
            writer = csv.writer(output)
            if is_new:
                writer.writerow(ALL_COLUMNS)
            # one physical line per row, so a CSV line number identifies the row
            writer.writerow([single_line(row.get(name, "")) for name in ALL_COLUMNS])
        fcntl.flock(lock_file, fcntl.LOCK_UN)


def read_rows(csv_path):
    """Returns (line number, row) pairs; the header is line 1."""
    with open(csv_path, newline="") as source:
        reader = csv.DictReader(source)
        return [(index + 2, row) for index, row in enumerate(reader)]
