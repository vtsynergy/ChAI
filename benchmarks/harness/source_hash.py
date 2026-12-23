"""Hash of the source files that produce a result, recorded in every harness and prototype CSV row.

    python source_hash.py                 # 16-hex hash of bridge/, lib/, benchmarks/, dist_paper/proto/,
                                          # dist_paper/coupling/, dist_paper/gnn/
    python source_hash.py --list          # the files it covers, one per line, relative to the ChAI root
    python source_hash.py --roots bridge lib --list

Source files: .chpl .cpp .cc .h .hpp .cu .py .sh .json .cmake .md and CMakeLists.txt, under 2 MB, outside
results*, archive, logs, build, build_bridge, deprecated, __pycache__ and data directories. The hash covers each
file's path and content, in sorted path order, so it changes when any covered file is added, removed or edited.
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS = ["bridge", "lib", "benchmarks", "dist_paper/proto", "dist_paper/coupling", "dist_paper/gnn"]
SOURCE_SUFFIXES = {".chpl", ".cpp", ".cc", ".h", ".hpp", ".cu", ".py", ".sh", ".json", ".cmake", ".md"}
EXCLUDED_DIRECTORIES = {"archive", "logs", "build", "build_bridge", "deprecated", "__pycache__", "data"}
MAXIMUM_BYTES = 2 * 1024 * 1024


def is_excluded(relative_path):
    return any(part in EXCLUDED_DIRECTORIES or part.startswith("results") for part in relative_path.parts[:-1])


def source_files(roots):
    files = []
    for root in roots:
        base = ROOT / root
        candidates = [base] if base.is_file() else base.rglob("*")
        for path in candidates:
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(ROOT)
            if is_excluded(relative):
                continue
            if path.suffix not in SOURCE_SUFFIXES and path.name != "CMakeLists.txt":
                continue
            if path.stat().st_size > MAXIMUM_BYTES:
                continue
            files.append(relative)
    return sorted(set(files))


def source_hash(roots=DEFAULT_ROOTS, length=16):
    digest = hashlib.sha256()
    for relative in source_files(roots):
        digest.update(str(relative).encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256((ROOT / relative).read_bytes()).digest())
    return digest.hexdigest()[:length]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS)
    parser.add_argument("--list", action="store_true")
    arguments = parser.parse_args()
    if arguments.list:
        for relative in source_files(arguments.roots):
            print(relative)
    else:
        print(source_hash(arguments.roots))
    return 0


if __name__ == "__main__":
    sys.exit(main())
