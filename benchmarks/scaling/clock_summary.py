"""Summarizes clock_probe.sh output. For each phase between two marks, takes the
samples with GPU utilization >= THR (default 90%) and prints the median SM clock,
power and temperature and the most common throttle reasons.

Usage: python clock_summary.py <clock dir> [THR]"""
import sys, statistics as st, datetime as dt, collections
d = sys.argv[1]
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 90.0  # busy = utilization >= THR percent
marks = [l.split() for l in open(f"{d}/marks.txt")]
marks = [(n, float(t)) for n, t in marks]
rows = []
for l in open(f"{d}/clk.csv"):
    p = [x.strip() for x in l.split(",")]
    try:
        ts = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        rows.append((ts, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), p[6]))
    except (ValueError, IndexError):
        pass
print(f"{'phase':16s} {'n':>4s} {'SM MHz med':>10s} {'min':>5s} {'max':>5s} {'power W':>8s} {'temp':>5s}  reasons")
for (name, t0), (_, t1) in zip(marks, marks[1:]):
    if name == "end":
        continue
    s = [r for r in rows if t0 <= r[0] < t1 and r[5] >= THR]
    if not s:
        print(f"{name:16s} no busy samples"); continue
    sm = [r[1] for r in s]
    rs = collections.Counter(r[6] for r in s).most_common(3)
    print(f"{name:16s} {len(s):4d} {st.median(sm):10.0f} {min(sm):5.0f} {max(sm):5.0f} {st.median([r[3] for r in s]):8.1f} "
          f"{st.median([r[4] for r in s]):5.0f}  {rs}")
