"""Summarize the conv-net fusion + channels_last sweep (run_fusion_sweep.sh).

Usage: python summarize_fusion.py results_fusion_a100 [--md]
Throughput (img/s, mean over runs) per model for every contender, plus:
  CL x / fuse x / both x   ChAI+Graphs gain over its own NCHW-unfused baseline
  vs RO (before -> after)  ChAI+Graphs / PyTorch torch.compile(reduce-overhead),
                           before (NCHW, unfused) and after (channels_last + fused)
  eager vs compile.default ChAI eager (cl+fuse) / torch.compile(default): both
                           sides fused + channels_last, neither uses CUDA graphs
"""
import re
import sys
from pathlib import Path
from statistics import mean

CHAI = re.compile(r"throughput:\s*train=\s*([0-9.]+)")
PT = re.compile(r"^\s+(\S+)\s+step=\s*[0-9.]+ us\s+([0-9.]+) img/s", re.M)

MODELS = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152", "vgg11", "vgg16",
          "vgg19", "densenet121", "googlenet", "squeezenet", "nin", "alexnet", "lenet5"]
COLS = [("G", "chai_graphs_base"), ("G+cl", "chai_graphs_cl"), ("G+fuse", "chai_graphs_fuse"),
        ("G+cl+fuse", "chai_graphs_clfuse"), ("E", "chai_eager_base"),
        ("E+cl+fuse", "chai_eager_clfuse"), ("PT eager", "eager"), ("PT eager+cl", "eager+chlast"),
        ("PT compile", "compile.default"), ("PT RO", "compile.RO"), ("PT MA", "compile.MA")]


def collect(d: Path):
    res = {}
    for f in d.glob("run*_*.log"):
        m = re.match(r"run\d+_(.+?)_(chai_\w+|pt)\.log$", f.name)
        if not m:
            continue
        model, kind = m.groups()
        txt = f.read_text(errors="ignore")
        if kind == "pt":
            for label, thr in PT.findall(txt):
                res.setdefault((model, label), []).append(float(thr))
        else:
            hit = CHAI.search(txt)
            if hit:
                res.setdefault((model, kind), []).append(float(hit.group(1)))
    return {k: mean(v) for k, v in res.items()}


def main():
    d = Path(sys.argv[1])
    md = "--md" in sys.argv
    r = collect(d)
    have = [c for c in COLS if any((m, c[1]) in r for m in MODELS)]
    hdr = ["model"] + [c[0] for c in have] + ["CL x", "fuse x", "both x",
                                              "vs RO before", "vs RO after", "E vs compile"]
    rows = []
    for m in MODELS:
        if not any((m, c[1]) in r for c in have):
            continue
        g = lambda k: r.get((m, k))
        ratio = lambda a, b: f"{g(a) / g(b):.3f}" if g(a) and g(b) else "n/a"
        row = [m] + [f"{g(k):.0f}" if g(k) else "n/a" for _, k in have]
        row += [ratio("chai_graphs_cl", "chai_graphs_base"), ratio("chai_graphs_fuse", "chai_graphs_base"),
                ratio("chai_graphs_clfuse", "chai_graphs_base"),
                ratio("chai_graphs_base", "compile.RO"), ratio("chai_graphs_clfuse", "compile.RO"),
                ratio("chai_eager_clfuse", "compile.default")]
        rows.append(row)
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "|".join(["---"] + ["--:"] * (len(hdr) - 1)) + "|")
        for row in rows:
            print("| " + " | ".join(row) + " |")
    else:
        w = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(hdr)]
        print("  ".join(h.rjust(w[i]) for i, h in enumerate(hdr)))
        for row in rows:
            print("  ".join(c.rjust(w[i]) for i, c in enumerate(row)))


if __name__ == "__main__":
    main()
