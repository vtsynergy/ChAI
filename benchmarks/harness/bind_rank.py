#!/usr/bin/python3
"""Binds one training process to its own CPU cores, then becomes the program.

    bind_rank.py <program> [arguments...]

The same rule for every launcher: CHAI_CORES_PER_GPU cores for each GPU the process drives (CHAI_PROCESS_GPUS,
default 1), starting at LOCAL_RANK times that many, in the order of the cores the process may use. Set by run_one.py;
started by torchrun (one process per GPU) or by Chapel's launcher (CHPL_LAUNCHER_REAL_WRAPPER, one process per node).
Prints one CHAI_BIND line, which run_one.py reads into the cpu_binding column.
"""

import os
import socket
import sys


def core_ranges(cores):
    """[0, 1, 2, 8] -> '0-2,8'"""
    ranges = []
    for core in sorted(cores):
        if ranges and core == ranges[-1][1] + 1:
            ranges[-1][1] = core
        else:
            ranges.append([core, core])
    return ",".join(f"{first}-{last}" if last > first else f"{first}" for first, last in ranges)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: bind_rank.py <program> [arguments...]")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    core_count = int(os.environ["CHAI_CORES_PER_GPU"]) * int(os.environ.get("CHAI_PROCESS_GPUS", "1"))
    allowed = sorted(os.sched_getaffinity(0))
    cores = allowed[local_rank * core_count:(local_rank + 1) * core_count]
    if len(cores) < core_count:
        raise SystemExit(f"bind_rank: local rank {local_rank} needs {core_count} cores, only {len(allowed)} are "
                         f"allowed on {socket.gethostname()}")
    os.sched_setaffinity(0, cores)
    host = socket.gethostname().split(".")[0]
    line = f"CHAI_BIND host={host} local_rank={local_rank} cores={core_ranges(os.sched_getaffinity(0))}\n"
    # one write, so lines of several processes do not mix
    os.write(1, line.encode())
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
