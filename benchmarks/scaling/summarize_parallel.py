#!/usr/bin/env python3
# Summarizes the sbatch_parallel.sh and sbatch_profile.sh logs under $CHAI_ROOT/benchmarks.
#
#   python summarize_parallel.py a100        # reads results_parallel_a100 and results_profile_a100
#
# Parallelism: aggregate training throughput (steps/s) of N independent GPT models for
#   ChAI (serial and coforall) and PyTorch (serial, threads, mp), with speedups.
# Profiling: per-phase host-dispatch time (us), ChAI vs PyTorch, with the PyTorch/ChAI ratio.
import os, re, sys, glob

ROOT = os.path.join(os.environ["CHAI_ROOT"], "benchmarks")
ARCH = sys.argv[1] if len(sys.argv) > 1 else "a100"


def gf(pat, s, cast=float, default=None):
    m = re.search(pat, s)
    return cast(m.group(1)) if m else default


# Parallelism
def summarize_parallel():
    d = f"{ROOT}/results_parallel_{ARCH}"
    if not os.path.isdir(d):
        print(f"[exp1] no dir {d}"); return
    # rows keyed by (size, N)
    rows = {}
    for f in sorted(glob.glob(f"{d}/chai_*.log")):
        base = os.path.basename(f)[len("chai_"):-4]        # e.g. small_N4
        if base == "smoke":
            continue
        s = open(f, errors="ignore").read()
        m = re.match(r"(\w+?)_N(\d+)", base)
        if not m:
            continue
        sz, n = m.group(1), int(m.group(2))
        r = rows.setdefault((sz, n), {})
        # PARALLEL and SERIAL agg_steps_s
        for line in s.splitlines():
            if line.startswith("SERIAL"):
                r["chai_serial"] = gf(r"agg_steps_s=([\d.]+)", line)
            elif line.startswith("PARALLEL"):
                r["chai_parallel"] = gf(r"agg_steps_s=([\d.]+)", line)
            elif line.startswith("SPEEDUP"):
                r["chai_speedup"] = gf(r"parallel/serial=([\d.]+)", line)
    for f in sorted(glob.glob(f"{d}/pt_*.log")):
        base = os.path.basename(f)[len("pt_"):-4]           # e.g. threads_small_N4
        m = re.match(r"(serial|threads|mp)_(\w+?)_N(\d+)", base)
        if not m:
            continue
        mode, sz, n = m.group(1), m.group(2), int(m.group(3))
        s = open(f, errors="ignore").read()
        r = rows.setdefault((sz, n), {})
        for line in s.splitlines():
            if line.startswith("AGG"):
                r[f"pt_{mode}"] = gf(r"agg_steps_s=([\d.]+)", line)

    print(f"\n{'='*96}\nParallelism, aggregate training throughput (steps/s), {ARCH}\n{'='*96}")
    hdr = ("size", "N", "chai_ser", "chai_par", "spdup", "pt_ser", "pt_thr", "pt_mp",
           "par/thr", "par/mp")
    print("{:<7}{:>4}{:>10}{:>10}{:>7}{:>9}{:>9}{:>9}{:>9}{:>9}".format(*hdr))
    for (sz, n) in sorted(rows, key=lambda k: (k[0], k[1])):
        r = rows[(sz, n)]
        cs, cp = r.get("chai_serial"), r.get("chai_parallel")
        pt_thr, pt_mp = r.get("pt_threads"), r.get("pt_mp")
        pthr = (cp / pt_thr) if (cp and pt_thr) else None
        pmp = (cp / pt_mp) if (cp and pt_mp) else None
        def c(v, w=10, p=1): return (f"{v:.{p}f}" if v is not None else "-").rjust(w)
        print(f"{sz:<7}{n:>4}{c(cs)}{c(cp)}{c(r.get('chai_speedup'),7,2)}"
              f"{c(r.get('pt_serial'),9)}{c(pt_thr,9)}{c(pt_mp,9)}{c(pthr,9,2)}{c(pmp,9,2)}")
    print("\nReading: chai_par/pt_thr = ChAI coforall advantage over GIL threads;")
    print("         chai_par/pt_mp  = advantage over multiprocessing (fork + per-proc CUDA ctx).")


# Per-phase profiling
def summarize_profile():
    d = f"{ROOT}/results_profile_{ARCH}"
    if not os.path.isdir(d):
        print(f"\n[exp2] no dir {d}"); return
    phases = ["zero_grad", "forward", "loss", "backward", "optim", "host_total", "full_step"]
    data = {}  # (front, adam) -> {phase: us}
    for f in sorted(glob.glob(f"{d}/*_phase_*.log")):
        s = open(f, errors="ignore").read()
        for line in s.splitlines():
            if line.startswith("PHASE"):
                front = gf(r"front=(\w+)", line, str)
                adam = gf(r"adam=(\w+)", line, str)
                data[(front, adam)] = {ph: gf(rf"{ph}=([\d.]+)", line) for ph in phases}
                data[(front, adam)]["frac"] = gf(r"frontend_frac=([\d.]+)", line)
    if not data:
        print(f"\n[exp2] no PHASE lines in {d}"); return
    print(f"\n{'='*96}\nEXP 2  Per-phase HOST-dispatch time (us), ChAI vs PyTorch, {ARCH}\n{'='*96}")
    for adam in ("pertensor", "fused"):
        chai, pt = data.get(("chai", adam)), data.get(("pytorch", adam))
        if not chai or not pt:
            continue
        print(f"\n-- adam={adam} --")
        print("{:<12}{:>10}{:>10}{:>10}".format("phase", "chai", "pytorch", "pt/chai"))
        for ph in phases:
            c, p = chai.get(ph), pt.get(ph)
            ratio = (p / c) if (c and p) else None
            def s(v, p_=2): return (f"{v:.{p_}f}" if v is not None else "-")
            print("{:<12}{:>10}{:>10}{:>10}".format(ph, s(c), s(p), s(ratio)))
        print(f"front-end fraction: chai={chai.get('frac')}  pytorch={pt.get('frac')}")


if __name__ == "__main__":
    summarize_parallel()
    summarize_profile()
