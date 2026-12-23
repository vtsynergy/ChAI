"""Summarizes DDP throughput runs on shared nodes, where co-located jobs can disturb a run.

Usage: python ddp_best_clean.py OUTDIR [fw1,fw2,...]

Reads OUTDIR/tp_<model>_[n<N>_]<mode>_<fw>_r<rep>.log (the ChAI and PyTorch benches
both print "training step mean=<us> us std=<us> us"). A run is clean when its
step-time std is below 1% of its mean; a disturbed run stays disturbed for its
whole duration. For each configuration the table shows the best clean run's step
time and its speed relative to c10d and to PyTorch DDP. '*' marks a configuration
with no clean run (the best disturbed run is shown); the last column counts clean
runs per fw.
"""
import collections
import glob
import os
import re
import sys

out = sys.argv[1]
FW = sys.argv[2].split(",") if len(sys.argv) > 2 else ["native", "natview", "c10d", "pt", "ptview"]
pat = re.compile(r"tp_(\w+?)_(?:n(\d+)_)?(eager|graphs)_(\w+)_r(\d+)\.log$")
R = collections.defaultdict(list)
for f in glob.glob(os.path.join(out, "tp_*.log")):
    m = pat.search(os.path.basename(f))
    if not m:
        continue
    s = re.findall(r"step mean=\s*([0-9.]+) us\s+std=\s*([0-9.]+) us", open(f, errors="replace").read())
    if s:
        mean, std = map(float, s[-1])
        R[(m[1], m[2] or "", m[3], m[4])].append((mean / 1000, std / 1000))


def best(k):
    v = R.get(k, [])
    clean = [a for a, s in v if s < 0.01 * a]
    if clean:
        return min(clean), True, len(clean), len(v)
    if v:
        return min(a for a, _ in v), False, 0, len(v)
    return None, False, 0, 0


print("best clean run per configuration: step ms (speed vs c10d); * = no clean run")
print(f"{'model':9s} {'n':>2s} {'mode':6s} " + "".join(f"{f:>17s}" for f in FW) + "   vs PT: " + " ".join(f for f in FW if f != "pt") + "   clean/runs")
for model, n, mode in sorted({k[:3] for k in R}, key=lambda k: (k[0], k[1], k[2] != "graphs")):
    c10d = best((model, n, mode, "c10d"))[0]
    pt = best((model, n, mode, "pt"))[0]
    cells, vspt, counts = [], [], []
    for f in FW:
        t, ok, nc, nr = best((model, n, mode, f))
        counts.append(f"{nc}/{nr}")
        if t is None:
            cells.append(f"{'-':>17s}"); continue
        rel = c10d / t if c10d else float("nan")
        cells.append(f"{t:9.1f}{'*' if not ok else ' '}({rel:5.3f})")
        if f != "pt":
            vspt.append(f"{(pt / t if pt else float('nan')):.3f}")
    print(f"{model:9s} {n:>2s} {mode:6s} " + "".join(cells) + "   " + " ".join(vspt) + "   " + " ".join(counts))
