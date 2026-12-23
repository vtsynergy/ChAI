"""Runs one configuration once and appends one row to benchmarks/harness/results/<experiment>.csv.

Called by the sbatch scripts that run_matrix.py generates.
"""

import argparse
import csv
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

from adapters import BINDING_LAUNCHERS, PROGRAMS, build_command, build_environment, fill_program_metadata, program_source
from harness_common import HARNESS_DIR, RESULTS_DIR, append_row, file_sha256, text_sha256
from source_hash import source_hash


def command_output(command, timeout=60):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def short_host():
    return socket.gethostname().split(".")[0]


def job_hosts():
    """The allocation's nodes, in Slurm's order; this node alone outside a job."""
    node_list = os.environ.get("SLURM_JOB_NODELIST", "")
    hosts = command_output(["scontrol", "show", "hostnames", node_list]).split() if node_list else []
    return hosts or [short_host()]


def on_every_host(hosts, command):
    """The output of a command run once on each host: directly if that is this node, else as a Slurm step."""
    if hosts == [short_host()]:
        return command_output(command, timeout=120)
    return command_output(["srun", "--overlap", f"--nodes={len(hosts)}", f"--ntasks={len(hosts)}",
                           f"--nodelist={','.join(hosts)}",
                           "--ntasks-per-node=1", "--cpu-bind=none", *command], timeout=180)


def probe_nodes(hosts, kill=""):
    """node_probe.py on every host of the run; returns its records in host order."""
    command = ["python3", str(HARNESS_DIR / "node_probe.py")]
    if kill:
        command += ["--kill", kill]
    records = {}
    for line in on_every_host(hosts, command).splitlines():
        if line.startswith("CHAI_NODE "):
            record = json.loads(line[len("CHAI_NODE "):])
            records[record["host"]] = record
    return [records[host] for host in hosts if host in records]


def telemetry_fields(records, moment):
    """Per-GPU values in nvidia-smi index order: GPUs joined by '/', nodes by '|' in node_list order."""
    def joined(column):
        return "|".join("/".join(gpu[column] for gpu in record["gpus"]) for record in records)
    if moment == "start":
        models = sorted({gpu[0] for record in records for gpu in record["gpus"]})
        drivers = sorted({gpu[1] for record in records for gpu in record["gpus"]})
        fields = {"gpu_model": "+".join(models), "driver_version": "+".join(drivers)}
        fields["gpu_processes_before"] = sum(len(record["gpu_processes"]) for record in records)
    else:
        fields = {"gpu_processes_after": sum(len(record["gpu_processes"]) for record in records)}
    fields.update({f"sm_clock_{moment}_mhz": joined(2), f"power_{moment}_w": joined(3),
                   f"temperature_{moment}_c": joined(4)})
    return fields


def slurm_fields(hosts, records):
    """Exclusive means the job does not share its nodes (OverSubscribe=NO) and sees every GPU on each of them."""
    job_id = os.environ.get("SLURM_JOB_ID", "")
    oversubscribe, totals = "", []
    if job_id:
        match = re.search(r"OverSubscribe=(\S+)", command_output(["scontrol", "show", "job", "-o", job_id]))
        oversubscribe = match.group(1) if match else ""
        for host in hosts:
            match = re.search(r"Gres=gpu:[^:\s]+:(\d+)", command_output(["scontrol", "show", "node", "-o", host]))
            totals.append(int(match.group(1)) if match else 0)
    visible = [len(record["gpus"]) for record in records]
    exclusive = int(oversubscribe == "NO" and len(visible) == len(hosts) and totals == visible and 0 not in totals)
    return {"job_id": job_id, "node_list": " ".join(hosts), "node_count": len(hosts), "oversubscribe": oversubscribe,
            "node_total_gpus": "|".join(str(total) for total in totals), "exclusive": exclusive,
            "gpus_per_node": "|".join(str(count) for count in visible)}


def chapel_about(binary):
    """Compile-time Chapel settings of a ChAI binary (its --about output) and a hash of them."""
    output = command_output([str(binary), "--about"], timeout=120)
    if not output.strip():
        return {"chapel_version": "unknown", "chapel_about_sha256": ""}
    match = re.search(r"[Vv]ersion:?\s+([0-9][^\s,]*)", output)
    return {"chapel_version": match.group(1) if match else "unknown", "chapel_about_sha256": text_sha256(output)}


def stop_run(run, process, log):
    """After a timeout: the run's Slurm step on every node, the launcher, then whatever is left on the run's nodes."""
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if run["launcher"] == "srun-torchrun" and job_id:
        for line in command_output(["squeue", "--noheader", "--steps", f"--jobs={job_id}", "--format=%i %j"]).splitlines():
            step_id, _, step_name = line.strip().partition(" ")
            if step_name.strip() == run["step_name"]:
                command_output(["scancel", "--signal=KILL", step_id])
                log.write(f"HARNESS: scancel --signal=KILL {step_id}\n")
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    if run["launcher"] not in BINDING_LAUNCHERS:
        return
    for attempt in range(6):
        records = probe_nodes(run["hosts"], kill=str(program_source(run)))
        killed = {record["host"]: record["killed"] for record in records if record["killed"]}
        left = {record["host"]: record["gpu_processes"] for record in records if record["gpu_processes"]}
        log.write(f"HARNESS: cleanup {attempt}: killed {killed}, GPU processes left {left}, "
                  f"{len(records)} of {len(run['hosts'])} nodes answered\n")
        if not left and not killed and len(records) == len(run["hosts"]):
            return
        time.sleep(5)


def run_with_timeout(run, command, log_path, environment):
    """Runs the command in its own session so a timeout can stop every process it started."""
    with open(log_path, "w") as log:
        log.write("COMMAND " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                   start_new_session=True)
        try:
            return process.wait(timeout=run["timeout"]), False
        except subprocess.TimeoutExpired:
            log.write(f"\nHARNESS: stopping the run after {run['timeout']} s\n")
            log.flush()
            stop_run(run, process, log)
            return None, True


def cpu_binding(log_path):
    """The cores of every training process, from bind_rank.py's lines in the log: 'host:rank=cores' per process."""
    bindings = set()
    for line in open(log_path, errors="replace"):
        match = re.search(r"CHAI_BIND host=(\S+) local_rank=(\d+) cores=([0-9,-]+)", line)
        if match:
            bindings.add((match.group(1), int(match.group(2)), match.group(3)))
    return ";".join(f"{host}:{rank}={cores}" for host, rank, cores in sorted(bindings))


def parse_key_values(items, label):
    pairs = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--{label} expects KEY=VALUE, got {item}")
        key, value = item.split("=", 1)
        pairs[key] = value
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--order-index", type=int, required=True)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--program", required=True, choices=sorted(PROGRAMS))
    parser.add_argument("--engine", required=True)
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--compile-mode", default="")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--strategy", default="ddp")
    parser.add_argument("--option", action="append", default=[], help="KEY=VALUE program option")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE added to the program's environment")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=400)
    parser.add_argument("--cores-per-gpu", type=int, default=0, help="required by srun-torchrun and chapel-multilocale")
    parser.add_argument("--loss-parity", default="", metavar="DIR",
                        help="also run the loss-parity steps from the initial weights in DIR (loss_parity.py)")
    parser.add_argument("--print-command", action="store_true", help="print the command and exit")
    arguments = parser.parse_args()

    presets = json.loads((HARNESS_DIR / "presets.json").read_text())
    if arguments.preset not in presets:
        raise SystemExit(f"unknown preset {arguments.preset}")
    run = {
        "program": arguments.program, "engine": arguments.engine, "launcher": arguments.launcher,
        "mode": arguments.mode, "compile_mode": arguments.compile_mode, "precision": arguments.precision,
        "strategy": arguments.strategy, "gpus": arguments.gpus, "nodes": arguments.nodes,
        "warmup": arguments.warmup, "iters": arguments.iters, "seed": arguments.seed,
        "model_fields": presets[arguments.preset], "options": parse_key_values(arguments.option, "option"),
        "timeout": arguments.timeout, "cores_per_gpu": arguments.cores_per_gpu,
    }
    hosts = job_hosts()
    if len(hosts) < arguments.nodes:
        raise SystemExit(f"the run needs {arguments.nodes} nodes, the job has {len(hosts)}")
    run["hosts"] = hosts[:arguments.nodes]
    extra_environment = parse_key_values(arguments.env, "env")

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    run_id = (f"{job_id}_{arguments.order_index:03d}_{arguments.configuration}_{arguments.preset}"
              f"_n{arguments.nodes}_g{arguments.gpus}_r{arguments.repetition}")
    run_directory = RESULTS_DIR / arguments.experiment
    run_directory.mkdir(parents=True, exist_ok=True)
    log_path = run_directory / f"{run_id}.log"
    program_csv_path = run_directory / f"{run_id}_row.csv"
    step_csv_path = run_directory / f"{run_id}_steps.csv"
    if arguments.loss_parity:
        run["options"].update({"init_dir": arguments.loss_parity, "loss_csv_out": run_directory / f"{run_id}_loss.csv"})
    # unique per run in the job: torchrun's store listens on port, ChAI's on port + 1; below the ephemeral range
    experiment_offset = int(text_sha256(arguments.experiment), 16) % 1000
    run["port"] = 11000 + 2 * ((experiment_offset * 7 + arguments.order_index) % 8000)
    run["step_name"] = f"h{experiment_offset}_{arguments.order_index}"
    run["node_cores"] = int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count()))
    command = build_command(run, program_csv_path, step_csv_path)
    environment = build_environment(run, os.environ, extra_environment)
    if arguments.print_command:
        print(" ".join(command))
        return 0
    source = program_source(run)
    row = {
        "experiment": arguments.experiment, "run_id": run_id, "repetition": arguments.repetition,
        "order_index": arguments.order_index, "configuration": arguments.configuration,
        "preset": arguments.preset, "launcher": arguments.launcher,
        "program_sha256": file_sha256(source), "source_hash": source_hash(),
        "chpl_rt_num_threads_per_locale": environment.get("CHPL_RT_NUM_THREADS_PER_LOCALE", ""),
        "omp_num_threads": environment.get("OMP_NUM_THREADS", ""),
        "qt_affinity": environment.get("QT_AFFINITY", ""),
        "cores_per_gpu": arguments.cores_per_gpu or "", "total_gpus": arguments.gpus,
        "extra_env": ";".join(f"{key}={value}" for key, value in sorted(extra_environment.items())),
        "log_path": str(log_path), "step_csv_path": str(step_csv_path), "command": " ".join(command),
    }
    if arguments.program == "chai":
        # the launcher of a multi-locale program answers --about itself, without starting a locale
        about_binary = command[0] if arguments.launcher == "chapel-multilocale" else source
        row.update(chapel_about(about_binary))
    before = probe_nodes(run["hosts"])
    row.update(slurm_fields(run["hosts"], before))
    row.update(telemetry_fields(before, "start"))

    start = time.time()
    row["start_time"] = datetime.datetime.now().isoformat(timespec="seconds")
    exit_code, timed_out = run_with_timeout(run, command, log_path, environment)
    row["end_time"] = datetime.datetime.now().isoformat(timespec="seconds")
    row["wall_seconds"] = f"{time.time() - start:.1f}"
    after = probe_nodes(run["hosts"])
    row.update(telemetry_fields(after, "end"))
    # a process that has ended can stay in nvidia-smi's list for a moment
    for _ in range(3):
        if row["gpu_processes_after"] == 0:
            break
        time.sleep(3)
        after = probe_nodes(run["hosts"])
        row["gpu_processes_after"] = telemetry_fields(after, "end")["gpu_processes_after"]
    if row["gpu_processes_after"]:
        print(f"GPU PROCESSES left after {run_id}: {[record['gpu_processes'] for record in after]}", flush=True)
    row["cpu_binding"] = cpu_binding(log_path)

    program_row = {}
    if program_csv_path.exists():
        with open(program_csv_path, newline="") as program_csv:
            rows = list(csv.DictReader(program_csv))
        if rows:
            program_row = fill_program_metadata(run, rows[0])
    row["exit_code"] = "" if exit_code is None else exit_code
    if timed_out:
        row["status"] = "timeout"
    elif exit_code == 0 and program_row:
        row["status"] = "ok"
    else:
        row["status"] = "failed"
    row.update(program_row)
    append_row(RESULTS_DIR / f"{arguments.experiment}.csv", row)
    print(f"RUN {run_id} status={row['status']} exit={row['exit_code']} wall={row['wall_seconds']}s "
          f"median_us={program_row.get('step_us_median', '')} "
          f"throughput={program_row.get('throughput_global', '')} {program_row.get('throughput_unit', '')}",
          flush=True)
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
