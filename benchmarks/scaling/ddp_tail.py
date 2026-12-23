"""Locates the exposed NCCL time of a DDP step: tail analysis of nsys sqlite traces.

Usage: python ddp_tail.py label1=trace1.sqlite [label2=trace2.sqlite ...]

Per step (steps split at the Adam kernels, as in ddp_timeline.py --per-step), on the
lowest-numbered GPU of each trace:
  bwd_end   end of the last non-NCCL kernel that starts before the step's last NCCL
            kernel ends (kernels starting later wait on the gradient sync: optimizer)
  tail      last NCCL end - bwd_end: all-reduce time left after the backward pass
  then each NCCL kernel of the step: start relative to bwd_end and duration, so the
  ones still running (or not yet started) when backward ends are visible.
Prints medians over steps.
Valid only when the communication stream runs nothing but NCCL (native engine with
NativeGradView): comm-side copy or divide kernels (native copy path, c10d) start
before the last all-reduce ends and would be taken for backward compute.
"""
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ddp_timeline import load  # noqa: E402


def steps(acts):
    adam = sorted((s, e) for s, e, n in acts if re.search("adam", n, re.I))
    starts, ends = [], []
    for i, (s, e) in enumerate(adam):
        if i == 0 or s - adam[i - 1][1] > 1_000_000:
            starts.append(s)
        if i + 1 == len(adam) or adam[i + 1][0] - e > 1_000_000:
            ends.append(e)
    # step k: from end of optimizer k to start of optimizer k+1
    return list(zip(ends, starts[1:]))


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def analyze(path):
    acts = load(path)
    rows = []
    for b0, a1 in steps(acts):
        nccl = sorted((s, e) for s, e, n in acts if b0 <= s < a1 + 1 and "nccl" in n)
        if not nccl:
            continue
        last = max(e for _, e in nccl)
        comp = [e for s, e, n in acts if b0 <= s < last and "nccl" not in n]
        if not comp:
            continue
        rows.append((max(comp), last, nccl))
    k = min(len(r[2]) for r in rows)
    tail = med([(last - be) / 1e3 for be, last, _ in rows])
    per = [(med([(r[2][i][0] - r[0]) / 1e3 for r in rows]), med([(r[2][i][1] - r[2][i][0]) / 1e3 for r in rows]))
           for i in range(k)]
    busy_after = med([sum(max(0, e - max(s, be)) for s, e in nc) / 1e3 for be, _, nc in rows])
    return tail, busy_after, per, len(rows)


def main():
  for a in sys.argv[1:]:
    lab, path = a.split("=", 1)
    tail, busy_after, per, n = analyze(path)
    print(f"== {lab}: {n} steps; {len(per)} all-reduces; exposed tail (bwd end -> last NCCL end) {tail:.0f} us; NCCL time after bwd end {busy_after:.0f} us")
    print("   NCCL kernels (start rel. to bwd end, duration), us:")
    print("   " + "  ".join(f"[{i}] {s:+.0f}/{d:.0f}" for i, (s, d) in enumerate(per)))


if __name__ == "__main__":
    main()
