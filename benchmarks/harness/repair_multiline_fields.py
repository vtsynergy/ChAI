"""Rewrites a harness CSV that has multi-line fields so that every row is on one line.

    python repair_multiline_fields.py results/dev_a100_4gpu.csv

Moves the original to results/archive/<name>_multiline.csv, then writes the same rows with
libtorch_git reduced to its 40-hex commit and any other multi-line value joined onto one line.
Measured columns are copied unchanged.
"""

import csv
import re
import sys
from pathlib import Path

from harness_common import single_line


def main():
    csv_path = Path(sys.argv[1]).resolve()
    archive_path = csv_path.parent / "archive" / f"{csv_path.stem}_multiline.csv"
    archive_path.parent.mkdir(exist_ok=True)
    if archive_path.exists():
        raise SystemExit(f"{archive_path} exists; not overwriting")
    with open(csv_path, newline="") as source:
        reader = csv.reader(source)
        header = next(reader)
        rows = list(reader)
    csv_path.rename(archive_path)
    git_index = header.index("libtorch_git")
    changed = 0
    with open(csv_path, "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        for row in rows:
            original = list(row)
            commits = re.findall(r"\b[0-9a-f]{40}\b", row[git_index])
            if "\n" in row[git_index] and commits:
                row[git_index] = commits[-1]
            row = [single_line(value) for value in row]
            changed += row != original
            writer.writerow(row)
    print(f"{csv_path}: {len(rows)} rows, {changed} repaired; original in {archive_path}")


if __name__ == "__main__":
    main()
