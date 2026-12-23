"""Per-step GPU kernel breakdown from `nsys stats -r cuda_gpu_kern_sum -f csv` output.

Usage: python kernel_breakdown.py STEPS label1=file1.csv label2=file2.csv [--top N]
Buckets every kernel by name (cuDNN conv fwd/dgrad/wgrad, GEMM, BN, ChAI fused,
Inductor-generated Triton, pooling, concat/copy, layout transposes, optimizer, ...)
and prints ms/step and kernels/step per bucket side by side, then the top kernels.
"""
import csv
import re
import sys
from collections import defaultdict

BUCKETS = [
    ("optimizer",        r"fused_adam|multi_tensor|FusedAdam"),
    ("triton:pool",      r"^triton_.*(max_pool|avg_pool|adaptive)"),
    ("triton:cat",       r"^triton_.*_cat"),
    ("triton:bn",        r"^triton_.*(batch_norm|native_batch_norm)"),
    ("triton:other",     r"^triton_"),
    ("attention",        r"fmha|flash|[Aa]ttention|sdpa"),
    ("layernorm",        r"layer_norm|LayerNorm|k_ln_"),
    ("softmax",          r"softmax|[Ss]oftMax"),
    ("gelu",             r"gelu|GeLU"),
    ("layout transpose", r"nchwToNhwc|nhwcToNchw|[Tt]ranspose"),
    ("conv wgrad",       r"wgrad"),
    ("conv dgrad",       r"dgrad"),
    ("conv fwd",         r"fprop|implicit|convolve|winograd|fft|conv2d|[Cc]onv"),
    ("gemm",             r"gemm|cutlass|cublas|Kernel2"),
    ("chai pool",        r"k_maxpool"),
    ("chai fused",       r"k_bn_|k_affine_relu|k_relu_bwd|k_bwd_finalize"),
    ("bn (aten/cudnn)",  r"batch_norm|batchnorm|BatchNorm|bn_fw|bn_bw|welford|bn_"),
    ("pool (aten)",      r"max_pool|MaxPool|avg_pool|AvgPool|adaptive"),
    ("dropout/rng",      r"dropout|bernoulli|philox|fused_dropout"),
    ("cat/copy",         r"CatArray|cat_|[Cc]opy|contiguous"),
    ("reduce",           r"reduce_kernel|Reduce"),
    ("loss/softmax",     r"softmax|nll|log_softmax|cross"),
    ("elementwise",      r"elementwise|vectorized|unrolled|fill"),
]


def bucket(name):
    for b, pat in BUCKETS:
        if re.search(pat, name):
            return b
    return "other"


def load(path):
    rows = []
    with open(path) as f:
        lines = [l for l in f if l.strip() and not l.startswith("Processing") and not l.startswith("NOTICE")]
    for r in csv.DictReader(lines):
        try:
            rows.append((r["Name"], float(r["Total Time (ns)"]), int(r["Instances"])))
        except (KeyError, ValueError):
            continue
    return rows


def main():
    steps = int(sys.argv[1])
    top = 15
    runs = []
    for a in sys.argv[2:]:
        if a.startswith("--top"):
            continue
        if "=" in a:
            lab, path = a.split("=", 1)
            runs.append((lab, load(path)))
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])

    agg = {}
    for lab, rows in runs:
        d = defaultdict(lambda: [0.0, 0])
        for n, t, k in rows:
            b = bucket(n)
            d[b][0] += t / steps / 1e6
            d[b][1] += k / steps
        agg[lab] = d
    names = [b for b, _ in BUCKETS] + ["other"]
    labs = [l for l, _ in runs]
    print(f"{'bucket':18s}" + "".join(f"{l + ' ms':>16s}{'#':>7s}" for l in labs))
    tot = {l: [0.0, 0] for l in labs}
    for b in names:
        if not any(b in agg[l] for l in labs):
            continue
        line = f"{b:18s}"
        for l in labs:
            ms, k = agg[l].get(b, [0.0, 0])
            tot[l][0] += ms; tot[l][1] += k
            line += f"{ms:16.3f}{k:7.0f}"
        print(line)
    print(f"{'TOTAL':18s}" + "".join(f"{tot[l][0]:16.3f}{tot[l][1]:7.0f}" for l in labs))

    for lab, rows in runs:
        print(f"\n== top {top} kernels: {lab} (ms/step, launches/step) ==")
        for n, t, k in sorted(rows, key=lambda r: -r[1])[:top]:
            print(f"  {t / steps / 1e6:8.3f}  {k / steps:5.1f}  [{bucket(n)}]  {n[:150]}")


if __name__ == "__main__":
    main()
