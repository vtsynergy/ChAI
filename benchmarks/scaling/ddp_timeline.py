"""Per-step timeline breakdown of a DDP step (compute, NCCL, overlap, idle) from nsys sqlite.

Usage: python ddp_timeline.py ITERS label1=trace1.sqlite label2=trace2.sqlite ... [--top N] [--per-step]
                              [--csv-out PATH]

--per-step: timeline rows are medians over steps (steps split at the optimizer kernels);
category sums stay means over the whole range.
--csv-out: also writes one CSV row per label and metric (median, p25, p75 over steps with --per-step).

Looks at the lowest-numbered GPU in each trace (rank 0) over the profiled range
(the timed iterations, cudaProfilerStart/Stop) and reports, per step:
  window       first to last GPU activity / ITERS (includes host gaps between steps)
  busy         union of all GPU activity (kernels, memcpy, memset)
  idle         window - busy: GPU waiting on the host (launch overhead, syncs)
  compute      union of non-NCCL activity
  nccl         union of NCCL kernels
  nccl exposed NCCL time with no compute running at the same time
  overlap      NCCL time hidden under compute
  nccl exposed (no copies), overlap (no copies): the same with compute = kernels only, so memcpy and
               memset (for example DDP's gradient-to-bucket copies) do not count as hiding communication
plus kernel-time sums per category (same buckets as kernel_breakdown.py, NCCL first).
"""
import re
import sqlite3
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from kernel_breakdown import BUCKETS  # noqa: E402

CATS = [("nccl", r"nccl")] + BUCKETS


def cat_of(name):
    for b, pat in CATS:
        if re.search(pat, name):
            return b
    return "other"


def union(iv):
    """Merge [s,e) intervals; return list of disjoint intervals."""
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def intersect(a, b):
    """Intersection length of two disjoint sorted interval lists."""
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def tables(con):
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


def load(path):
    con = sqlite3.connect(path)
    have = tables(con)
    dev = con.execute("select min(deviceId) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    names = dict(con.execute("select id, value from StringIds"))
    kern = [(s, e, names.get(n, "?"))
            for s, e, n in con.execute(
                "select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=?", (dev,))]
    other = []
    for t, label in [("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")]:
        if t in have:
            other += [(s, e, label) for s, e in con.execute(f"select start, end from {t} where deviceId=?", (dev,))]
    return kern + other


PER_STEP = False
# per-step p25 and p75 of each metric, keyed by id() of the medians dict
QUARTILES = {}


def per_step_medians(acts):
    """Split the trace into steps at the end of each optimizer-kernel cluster
    (the optimizer runs last in a step) and return the median over steps of each
    timeline metric. The median ignores one-off stalls, such as NCCL on this node
    spinning while the profiler starts on another node."""
    opt = sorted((s, e) for s, e, n in acts if re.search("adam", n, re.I))
    if len(opt) < 3:   # no Adam kernels by name: fall back to the optimizer category
        opt = sorted((s, e) for s, e, n in acts if cat_of(n) == "optimizer")
    if len(opt) < 3:
        return None
    ends = []
    for i, (s, e) in enumerate(opt):
        if i + 1 == len(opt) or opt[i + 1][0] - e > 1_000_000:   # next optimizer kernel > 1 ms later
            ends.append(e)
    rows = []
    for b0, b1 in zip(ends, ends[1:]):
        clip = [(max(s, b0), min(e, b1), n) for s, e, n in acts if e > b0 and s < b1]
        allu = union([(s, e) for s, e, _ in clip])
        nc = union([(s, e) for s, e, n in clip if "nccl" in n])
        co = union([(s, e) for s, e, n in clip if "nccl" not in n])
        ov = intersect(nc, co)
        kernels_only = union([(s, e) for s, e, n in clip if "nccl" not in n and n not in ("memcpy", "memset")])
        kernel_overlap = intersect(nc, kernels_only)
        rows.append({"window": b1 - b0, "busy": length(allu), "idle": (b1 - b0) - length(allu),
                     "compute": length(co), "nccl": length(nc), "nccl exposed": length(nc) - ov,
                     "overlap": ov, "nccl exposed (no copies)": length(nc) - kernel_overlap,
                     "overlap (no copies)": kernel_overlap})
    quantile = lambda k, q: sorted(r[k] for r in rows)[min(len(rows) - 1, int(q * len(rows)))] * 1e-3
    m = {k: quantile(k, 0.5) for k in rows[0]}
    m["steps (median of)"] = len(rows)
    QUARTILES[id(m)] = {k: (quantile(k, 0.25), quantile(k, 0.75)) for k in rows[0]}
    return m


def analyze(path, iters):
    acts = load(path)
    t0 = min(a[0] for a in acts); t1 = max(a[1] for a in acts)
    allu = union([(s, e) for s, e, _ in acts])
    nccl = union([(s, e) for s, e, n in acts if re.search("nccl", n)])
    comp = union([(s, e) for s, e, n in acts if not re.search("nccl", n)])
    ov = intersect(nccl, comp)
    cats = defaultdict(float); cnt = defaultdict(int); per_kernel = defaultdict(float)
    for s, e, n in acts:
        c = n if n in ("memcpy", "memset") else cat_of(n)
        cats[c] += e - s; cnt[c] += 1
        per_kernel[n] += e - s
    us = 1e-3 / iters  # ns total -> us per step
    if PER_STEP:
        m = per_step_medians(acts)
        if m:
            return m, {c: v * us for c, v in cats.items()}, {c: v / iters for c, v in cnt.items()}, \
                {k: v * us for k, v in per_kernel.items()}
    m = {
        "window": (t1 - t0) * us, "busy": length(allu) * us,
        "idle": ((t1 - t0) - length(allu)) * us,
        "compute": length(comp) * us, "nccl": length(nccl) * us,
        "nccl exposed": (length(nccl) - ov) * us, "overlap": ov * us,
        "kernels/step": len(acts) / iters,
    }
    return m, {c: v * us for c, v in cats.items()}, {c: v / iters for c, v in cnt.items()}, \
        {k: v * us for k, v in per_kernel.items()}


def main():
    iters = int(sys.argv[1])
    top = 0
    args = sys.argv[2:]
    global PER_STEP
    if "--per-step" in args:
        PER_STEP = True; args.remove("--per-step")
    if "--top" in args:
        i = args.index("--top"); top = int(args[i + 1]); del args[i:i + 2]
    csv_out = ""
    if "--csv-out" in args:
        i = args.index("--csv-out"); csv_out = args[i + 1]; del args[i:i + 2]
    runs = []
    for a in args:
        lab, path = a.split("=", 1)
        try:
            runs.append((lab, *analyze(path, iters)))
        except Exception as ex:  # missing trace, empty range
            print(f"# {lab}: cannot analyze {path}: {ex}")
    if not runs:
        return
    if csv_out:
        import csv
        traces = dict(a.split("=", 1) for a in args)
        with open(csv_out, "w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["label", "trace", "per_step", "metric", "value_us", "p25_us", "p75_us"])
            for r in runs:
                quartiles = QUARTILES.get(id(r[1]), {})
                for k, v in r[1].items():
                    p25, p75 = quartiles.get(k, ("", ""))
                    writer.writerow([r[0], traces[r[0]], int(PER_STEP), k, f"{v:.1f}",
                                     f"{p25:.1f}" if p25 != "" else "", f"{p75:.1f}" if p75 != "" else ""])
                # kernel time per category: mean per step over the whole range, no quartiles
                for category, value in sorted(r[2].items(), key=lambda kv: -kv[1]):
                    writer.writerow([r[0], traces[r[0]], 0, f"category {category}", f"{value:.1f}", "", ""])
        print(f"# wrote {csv_out}")
    w = max(14, *(len(r[0]) + 2 for r in runs))
    print("per step, us".ljust(22) + "".join(r[0].rjust(w) for r in runs))
    for k in runs[0][1]:
        print(k.ljust(22) + "".join(f"{r[1][k]:{w}.1f}" for r in runs))
    print("-- kernel time by category (us/step, count/step)")
    allc = sorted({c for r in runs for c in r[2]}, key=lambda c: -max(r[2].get(c, 0) for r in runs))
    for c in allc:
        print(c.ljust(22) + "".join(f"{r[2].get(c, 0):{w - 7}.1f} ({r[3].get(c, 0):4.0f})".rjust(w + 1) for r in runs))
    if top:
        for r in runs:
            print(f"-- top {top} kernels, {r[0]} (us/step)")
            for k, v in sorted(r[4].items(), key=lambda kv: -kv[1])[:top]:
                print(f"{v:10.1f}  [{cat_of(k)}] {k[:110]}")


if __name__ == "__main__":
    main()
