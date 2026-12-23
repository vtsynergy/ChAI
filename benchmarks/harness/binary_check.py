"""Checks, before a multi-node job runs anything, that every binary it runs is up to date with its sources.

    python3 binary_check.py [--except BINARY]

For each binary of the four setups and of the gradient and average tests, and for the bridge objects linked into them:
  - it is newer than every file it is built from
  - it is newer than the last commit that changed one of those files (skipped for chai_fused_ops.o, which is
    older than the first commit of its source)
  - none of those files differs from HEAD
Prints one line per file checked, except BINARY (for the job that builds it). Exit status 0 only if all pass.
PyTorch is not compiled here, so nothing is checked for it.
"""

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTO = "dist_paper/proto"
KERNELS = "build/chai_fused_ops.o"


def paths(*patterns):
    """Files that match, relative to the ChAI root. A pattern that matches nothing is an error in this script."""
    found = []
    for pattern in patterns:
        matches = sorted(path.relative_to(ROOT) for path in ROOT.glob(pattern) if path.is_file())
        if not matches:
            raise SystemExit(f"binary_check: nothing matches {pattern}")
        found += matches
    return found


def build_steps():
    """(built file, sources, built files it is made from), in build order."""
    headers = paths("bridge/include/*.h", "bridge/include/*.hpp", "bridge/third_party/nccl-2.21.5/nccl.h")
    bridge = paths("bridge/lib/*.cpp", "CMakeLists.txt") + headers
    modules = paths("lib/**/*.chpl") + headers
    archive, proto_archive = "build/libbridge_objs.a", f"{PROTO}/build_bridge/libbridge_objs.a"
    driver = paths("benchmarks/chai/BenchDdp.chpl")
    chapel_ddp = paths(f"{PROTO}/ChapelDDP.chpl")
    return [
        (KERNELS, paths("bridge/lib/fused_ops.cu", "bridge/include/chai_fused_ops.h"), []),
        (archive, bridge, [KERNELS]),
        ("build/ddp_parity", modules + paths("test/tiny/ddp_parity.chpl"), [archive]),
        ("build/bench_models_ddp", modules + driver + paths("benchmarks/chai/bench_models_ddp.chpl"), [archive]),
        (proto_archive, bridge, [KERNELS]),
        (f"{PROTO}/build/proto_ddp_parity_real", modules + chapel_ddp + paths(f"{PROTO}/proto_ddp_parity.chpl"),
         [proto_archive]),
        (f"{PROTO}/build/bench_chapel_ddp_real",
         modules + chapel_ddp + driver + paths(f"{PROTO}/bench_chapel_ddp.chpl"), [proto_archive]),
        ("dist_paper/parity_diag/build/engine_average",
         modules + driver + paths("dist_paper/parity_diag/engine_average.chpl"), [archive]),
        # Chapel's launchers, linked after the program they start
        (f"{PROTO}/build/proto_ddp_parity", [], [f"{PROTO}/build/proto_ddp_parity_real"]),
        (f"{PROTO}/build/bench_chapel_ddp", [], [f"{PROTO}/build/bench_chapel_ddp_real"]),
    ]


def git(*arguments):
    # no optional locks: a job must not take the index lock of a commit
    return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *arguments], capture_output=True, text=True,
                          check=True).stdout


def modified(path):
    return (ROOT / path).stat().st_mtime


def problems_of(built, sources, parts):
    if not (ROOT / built).is_file():
        return ["missing"]
    problems = []
    built_time = modified(built)
    for path in [*sources, *parts]:
        if not (ROOT / path).is_file():
            problems.append(f"{path} is missing")
        elif modified(path) >= built_time:
            problems.append(f"{path} is newer")
    if sources:
        names = [str(path) for path in sources]
        commit, _, commit_time = git("log", "-1", "--format=%h %ct", "--", *names).strip().partition(" ")
        if built != KERNELS and (not commit_time or float(commit_time) >= built_time):
            problems.append(f"commit {commit or 'unknown'} changed its sources after it was built")
        problems += [f"not committed: {line}" for line in git("status", "--porcelain", "--", *names).splitlines()]
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--except", dest="skipped", default="")
    skipped = parser.parse_args().skipped
    steps = build_steps()
    if skipped and skipped not in [built for built, _, _ in steps]:
        raise SystemExit(f"binary_check: {skipped} is not one of the binaries it checks")
    failures = 0
    for built, sources, parts in steps:
        if built == skipped:
            continue
        problems = problems_of(built, sources, parts)
        failures += 1 if problems else 0
        if problems:
            print(f"BINARY FAIL {built}: " + "; ".join(problems))
        else:
            built_at = datetime.datetime.fromtimestamp(modified(built)).isoformat(timespec="seconds")
            print(f"BINARY OK   {built}: built {built_at}, newer than its {len(sources) + len(parts)} inputs")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
