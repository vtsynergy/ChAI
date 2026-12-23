"""Static comparison of ChAI's libtorch tree and the PyTorch wheel: versions, bundled CUDA libraries, exported symbols.

    python libtorch_build_compare.py --csv-out <file>

No GPU and no torch import: it reads version files, wheel RECORD files, file sizes, SHA-256 hashes and `nm -D` output.
The wheel-repair tool names a library it bundles <name>-<first 8 hex of the original file's SHA-256>, so a bundled
file is the same original binary as a wheel file whose SHA-256 starts with those 8 hex digits (only relinked).
The import rows list the symbols the wheel's libtorch_python.so needs from the wheel's torch libraries that ChAI's
torch libraries do not export, which is why LD_PRELOAD of ChAI's libraries into the wheel's Python fails.
The last row counts the nccl* symbols each libtorch_cuda.so exports (NCCL linked in, or a separate libnccl.so.2).
"""

import os
import argparse
import csv
import hashlib
import re
import subprocess
import sys
from pathlib import Path

CHAI_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CHAI_ROOT / "benchmarks" / "harness"))
from source_hash import source_hash

TORCH_LIBRARIES = ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"]
COLUMNS = ["kind", "component", "chai_file", "chai_bytes", "chai_detail", "wheel_file", "wheel_bytes", "wheel_detail",
           "relation", "source_hash"]
BUNDLED_NAME = re.compile(r"^(.+?)-([0-9a-f]{8})(\.so.*)$")


def stem_and_hash(file_name):
    match = BUNDLED_NAME.match(file_name)
    if match:
        return match.group(1), match.group(2)
    return file_name.split(".so")[0], None


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def package_of_files(site_packages):
    # map each installed file (relative to site-packages) to the "name version" of the package that installed it
    owners = {}
    for dist_info in site_packages.glob("*.dist-info"):
        if not (dist_info.name.startswith("nvidia_") or dist_info.name.startswith("torch-")):
            continue
        name, version = dist_info.name[:-len(".dist-info")].split("-", 1)
        record = dist_info / "RECORD"
        if not record.exists():
            continue
        for line in record.read_text().splitlines():
            owners[line.split(",", 1)[0]] = f"{name} {version}"
    return owners


def exported_symbols(path):
    output = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True, check=True).stdout
    return {fields[-1].split("@")[0] for fields in (line.split() for line in output.splitlines()) if len(fields) >= 3}


def undefined_symbols(path):
    output = subprocess.run(["nm", "-D", "--undefined-only", str(path)], capture_output=True, text=True, check=True).stdout
    return {line.split()[-1].split("@")[0] for line in output.splitlines() if line.strip()}


def demangle(symbols):
    output = subprocess.run(["c++filt"], input="\n".join(symbols), capture_output=True, text=True, check=True).stdout
    return dict(zip(symbols, output.splitlines()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chai-libtorch", type=Path, default=CHAI_ROOT / "libtorch")
    parser.add_argument("--site-packages", type=Path,
                        default=Path(os.environ.get("CHAI_VENV", sys.prefix)) / "lib/python3.11/site-packages")
    parser.add_argument("--libstdcxx", type=Path, default=Path("/usr/lib64/libstdc++.so.6"))
    parser.add_argument("--csv-out", type=Path, required=True)
    arguments = parser.parse_args()

    chai_root = arguments.chai_libtorch.resolve()
    chai_library_directory = chai_root / "lib"
    site_packages = arguments.site_packages
    wheel_torch_directory = site_packages / "torch"
    owners = package_of_files(site_packages)
    hash_value = source_hash()
    rows = []

    def add(kind, component, chai_file="", chai_bytes="", chai_detail="", wheel_file="", wheel_bytes="",
            wheel_detail="", relation=""):
        rows.append({"kind": kind, "component": component, "chai_file": chai_file, "chai_bytes": chai_bytes,
                     "chai_detail": chai_detail, "wheel_file": wheel_file, "wheel_bytes": wheel_bytes,
                     "wheel_detail": wheel_detail, "relation": relation, "source_hash": hash_value})

    # build version and commit
    chai_version = (chai_root / "build-version").read_text().strip()
    chai_commit = (chai_root / "build-hash").read_text().split()[-1]
    version_text = (wheel_torch_directory / "version.py").read_text()
    wheel_version = re.search(r"__version__ = '([^']+)'", version_text).group(1)
    wheel_commit = re.search(r"git_version = '([^']+)'", version_text).group(1)
    add("build", "version", str(chai_root / "build-version"), "", chai_version, str(wheel_torch_directory / "version.py"),
        "", wheel_version, "same" if chai_version == wheel_version else "different")
    add("build", "commit", str(chai_root / "build-hash"), "", chai_commit, str(wheel_torch_directory / "version.py"),
        "", wheel_commit, "same" if chai_commit == wheel_commit else "different")

    # vendor libraries: ChAI's lib/ against the wheel's nvidia packages, cuSPARSELt and torch/lib
    torch_names = {name.split(".so")[0] for name in TORCH_LIBRARIES}
    chai_vendor = {}
    for path in sorted(chai_library_directory.glob("*.so*")):
        stem, name_hash = stem_and_hash(path.name)
        if stem.startswith(("libc10", "libtorch", "libcaffe2", "libaoti", "libbackend", "libjitbackend", "libshm",
                            "libnnapi", "libtorchbind")) or stem in torch_names:
            continue
        chai_vendor[stem] = (path, name_hash)
    wheel_vendor = {}
    wheel_candidates = list(site_packages.glob("nvidia/*/lib/*.so*")) + list(site_packages.glob("cusparselt/lib/*.so*"))
    wheel_candidates += list(wheel_torch_directory.glob("lib/libgomp*.so*"))
    for path in sorted(wheel_candidates):
        stem, name_hash = stem_and_hash(path.name)
        wheel_vendor[stem] = (path, name_hash)
    for stem in sorted(set(chai_vendor) | set(wheel_vendor)):
        chai_path, chai_hash = chai_vendor.get(stem, (None, None))
        wheel_path, wheel_hash = wheel_vendor.get(stem, (None, None))
        package = owners.get(str(wheel_path.relative_to(site_packages)), "") if wheel_path else ""
        chai_detail = f"name hash {chai_hash}" if chai_hash else ""
        wheel_detail = package
        if chai_path is None:
            relation = "only in the wheel (no separate file in ChAI's lib/)"
        elif wheel_path is None:
            relation = "only in ChAI's lib/"
        elif chai_hash and wheel_hash:
            wheel_detail = f"{package}; name hash {wheel_hash}".strip("; ")
            relation = "same original binary" if chai_hash == wheel_hash else "different original binaries"
        elif chai_hash:
            wheel_sha = file_sha256(wheel_path)
            wheel_detail = f"{package}; sha256 {wheel_sha[:16]}".strip("; ")
            relation = ("same original binary (ChAI's copy relinked)" if wheel_sha.startswith(chai_hash)
                        else "different original binaries")
        elif chai_path.stat().st_size != wheel_path.stat().st_size:
            relation = "different files (sizes differ)"
        else:
            chai_sha, wheel_sha = file_sha256(chai_path), file_sha256(wheel_path)
            chai_detail, wheel_detail = f"sha256 {chai_sha[:16]}", f"{package}; sha256 {wheel_sha[:16]}".strip("; ")
            relation = "identical files" if chai_sha == wheel_sha else "different files (same size)"
        add("vendor library", stem, str(chai_path or ""), chai_path.stat().st_size if chai_path else "", chai_detail,
            str(wheel_path or ""), wheel_path.stat().st_size if wheel_path else "", wheel_detail, relation)

    # torch libraries: sizes and exported symbol counts
    chai_exports, wheel_exports = {}, {}
    for name in TORCH_LIBRARIES:
        chai_path, wheel_path = chai_library_directory / name, wheel_torch_directory / "lib" / name
        chai_exports[name], wheel_exports[name] = exported_symbols(chai_path), exported_symbols(wheel_path)
        add("torch library", name, str(chai_path), chai_path.stat().st_size, f"exports {len(chai_exports[name])}",
            str(wheel_path), wheel_path.stat().st_size, f"exports {len(wheel_exports[name])}",
            "same size" if chai_path.stat().st_size == wheel_path.stat().st_size else "different files (sizes differ)")

    # import check: what the wheel's libtorch_python.so takes from the wheel's torch libraries that ChAI's do not export
    python_library = wheel_torch_directory / "lib" / "libtorch_python.so"
    needed = undefined_symbols(python_library)
    all_chai_exports = set().union(*chai_exports.values())
    libstdcxx_exports = exported_symbols(arguments.libstdcxx) if arguments.libstdcxx.exists() else set()
    missing = sorted(symbol for symbol in needed if symbol not in all_chai_exports
                     and any(symbol in exports for exports in wheel_exports.values()))
    names = demangle(missing) if missing else {}
    for symbol in missing:
        providers = [name for name, exports in wheel_exports.items() if symbol in exports]
        relation = (f"also exported by {arguments.libstdcxx}" if symbol in libstdcxx_exports
                    else "blocks the import (no other provider)")
        add("import", names[symbol], "", "", "not exported", str(python_library), "",
            "needed; exported by " + " ".join(providers), relation)
    needed_from_torch = sum(1 for symbol in needed if any(symbol in exports for exports in wheel_exports.values()))
    blocking = sum(1 for row in rows if row["kind"] == "import" and row["relation"].startswith("blocks"))
    add("import summary", "libtorch_python.so symbols", "", "", f"{needed_from_torch - len(missing)} of {needed_from_torch} exported",
        str(python_library), "", f"{len(needed)} undefined, {needed_from_torch} from the wheel's torch libraries",
        f"{len(missing)} missing from ChAI's exports, {blocking} with no other provider")

    # NCCL: exported from libtorch_cuda.so (linked in) or loaded as a separate libnccl.so.2
    chai_nccl = sorted(symbol for symbol in chai_exports["libtorch_cuda.so"] if symbol.startswith("nccl"))
    wheel_nccl = sorted(symbol for symbol in wheel_exports["libtorch_cuda.so"] if symbol.startswith("nccl"))
    linked = "linked into" if chai_nccl else "not in"
    add("torch library", "nccl symbols in libtorch_cuda.so", str(chai_library_directory / "libtorch_cuda.so"), "",
        f"exports {len(chai_nccl)} nccl* symbols" + (" (ncclGetVersion included)" if "ncclGetVersion" in chai_nccl else ""),
        str(wheel_torch_directory / "lib" / "libtorch_cuda.so"), "", f"exports {len(wheel_nccl)} nccl* symbols",
        f"NCCL {linked} ChAI's libtorch_cuda.so; the wheel's libtorch_cuda.so exports {len(wheel_nccl)}")

    with open(arguments.csv_out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for line_number, row in enumerate(rows, start=2):
        print(line_number, " | ".join(str(row[column]) for column in COLUMNS if column not in ("chai_file", "wheel_file",
                                                                                                 "source_hash")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
