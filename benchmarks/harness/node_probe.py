"""Prints one JSON line about this node: its GPUs and the processes on them. Run by run_one.py on every node of a
run, before and after it.

    python3 node_probe.py [--kill PROGRAM]

--kill: first sends SIGKILL to this user's processes that run PROGRAM (full path of a binary or Python script). Used
after a timeout, on the job's nodes: processes that Chapel's launcher started over ssh are not in the Slurm step, so
scancel does not reach them.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
from pathlib import Path


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def kill_program(program):
    killed = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in (os.getpid(), os.getppid()):
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            executable = os.readlink(entry / "exe")
            arguments = [part.decode(errors="replace") for part in (entry / "cmdline").read_bytes().split(b"\0")]
            is_script = os.path.basename(executable).startswith("python") and program in arguments[1:3]
            if executable == program or is_script:
                os.kill(int(entry.name), signal.SIGKILL)
                killed.append(int(entry.name))
        except OSError:
            continue
    return killed


def owner(pid):
    """Whose process it is, without naming other users."""
    try:
        return "mine" if os.stat(f"/proc/{pid}").st_uid == os.getuid() else "other"
    except OSError:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kill", default="")
    arguments = parser.parse_args()
    killed = kill_program(arguments.kill) if arguments.kill else []
    gpu_output = command_output(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,power.draw,temperature.gpu",
                                 "--format=csv,noheader,nounits"])
    gpus = [[field.strip() for field in line.split(",")] for line in gpu_output.splitlines() if line.strip()]
    process_output = command_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    print("CHAI_NODE " + json.dumps({
        "host": socket.gethostname().split(".")[0], "gpus": gpus, "killed": killed,
        "gpu_processes": [f"{line.strip()}:{owner(line.strip())}" for line in process_output.splitlines() if line.strip()],
        "cores": len(os.sched_getaffinity(0)),
    }), flush=True)


if __name__ == "__main__":
    main()
