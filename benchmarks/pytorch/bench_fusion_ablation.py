"""Inductor fusion vs channels-last layout ablation for the convolutional models.

torch.compile(reduce-overhead) combines three things: CUDA-graph capture (which
ChAI Graphs also has), operator fusion, and channels-last layout selection
(layout_optimization). This script holds model, inputs and optimizer fixed and
toggles two Inductor knobs to separate fusion from layout.

Configs (all: training step fwd+bwd+fused Adam, batch 128, CIFAR-shaped, fp32):
  eager              NCHW, no compile                       (reference)
  eager+chlast       channels_last, no compile              (layout only, no fusion)
  compile.default    torch.compile(default)                 (fusion + layout, no CUDA graph)
  compile.default-nolay  + layout_optimization=False        (fusion only)
  compile.RO         torch.compile(reduce-overhead)         (PyTorch Graphs: graph + fusion + layout)
  compile.RO-nolay   + layout_optimization=False            (graph + fusion, no layout)
compile.MA (max-autotune) runs only when named in --configs.

Main ratios:
  eager+chlast / eager          -> channels-last layout alone, no fusion
  compile.RO / eager            -> the full PyTorch Graphs speedup
  compile.RO / compile.RO-nolay -> the layout share, with graph and fusion held
  compile.RO-nolay / eager      -> graph + fusion without layout
If eager+chlast recovers a large share of the speedup, layout is a lever of its
own, separate from fusion.
"""
import argparse
import os
import statistics
import time
import torch
import torch._dynamo
import torch._inductor.config as ind

from models import build_model


def make_model_opt(args, dev, channels_last):
    m = build_model(args).to(dev)
    m.train()
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, fused=True)  # same optimizer as the pt_compile suite config
    return m, opt


def time_step(model, x, target, opt, sync, warmup, iters):
    def step():
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float(), target)
        loss.backward()
        opt.step()
    for _ in range(warmup):
        step()
    sync()
    prof = os.environ.get("CHAI_PROFILE_RANGE") == "1"   # nsys --capture-range=cudaProfilerApi
    if prof:
        torch.cuda.cudart().cudaProfilerStart()
    ts = []
    for _ in range(iters):
        sync(); t0 = time.perf_counter()
        step()
        sync(); t1 = time.perf_counter()
        ts.append((t1 - t0) * 1e6)
    if prof:
        torch.cuda.cudart().cudaProfilerStop()
    return statistics.mean(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--vgg-pool", type=int, default=7)
    p.add_argument("--vgg-bn", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=6)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=80)
    p.add_argument("--configs", default="",
                   help="comma list of config labels to run (default: the six below)")
    args = p.parse_args()

    assert torch.cuda.is_available(), "need CUDA"
    dev = torch.device("cuda")
    sync = torch.cuda.synchronize
    print(f"# torch {torch.__version__}  gpu={torch.cuda.get_device_name(0)}", flush=True)
    print(f"# model={args.model} batch={args.batch} img={args.img_h}x{args.img_w} "
          f"fused-Adam fp32 warmup={args.warmup} iters={args.iters}", flush=True)

    x = torch.randn(args.batch, 3, args.img_h, args.img_w, device=dev)
    target = torch.arange(args.batch, device=dev) % args.num_classes

    # (label, compile_mode|None, layout_optimization, channels_last_eager)
    configs = [
        ("eager",                  None,              True,  False),
        ("eager+chlast",           None,              True,  True),
        ("compile.default",        "default",         True,  False),
        ("compile.default-nolay",  "default",         False, False),
        ("compile.RO",             "reduce-overhead", True,  False),
        ("compile.RO-nolay",       "reduce-overhead", False, False),
        # opt-in: Inductor autotuned kernels + CUDA graphs
        ("compile.MA",             "max-autotune",    True,  False),
    ]
    want = [c for c in args.configs.split(",") if c]
    configs = [c for c in configs if (c[0] in want if want else c[0] != "compile.MA")]

    results = {}
    for label, cmode, layout_opt, chlast in configs:
        torch._dynamo.reset()
        ind.layout_optimization = layout_opt
        model, opt = make_model_opt(args, dev, chlast)
        xin = x.to(memory_format=torch.channels_last) if chlast else x
        if cmode is not None:
            model = torch.compile(model, mode=cmode)
        try:
            us = time_step(model, xin, target, opt, sync, args.warmup, args.iters)
            thr = args.batch * 1e6 / us
            results[label] = thr
            print(f"  {label:24s} step={us:9.1f} us   {thr:9.1f} img/s", flush=True)
        except Exception as e:
            results[label] = None
            print(f"  {label:24s} FAILED: {type(e).__name__}: {str(e)[:160]}", flush=True)
        del model, opt
        torch.cuda.empty_cache()

    def r(a, b):
        return f"{results[a]/results[b]:.3f}x" if results.get(a) and results.get(b) else "n/a"

    print(f"\n## {args.model} attribution (throughput ratios; >1 = first is faster)", flush=True)
    print(f"  full PyTorch-Graphs speedup  compile.RO / eager           = {r('compile.RO','eager')}", flush=True)
    print(f"  channels-last alone (NO fus) eager+chlast / eager         = {r('eager+chlast','eager')}", flush=True)
    print(f"  graph+fusion, NO layout      compile.RO-nolay / eager     = {r('compile.RO-nolay','eager')}", flush=True)
    print(f"  LAYOUT's share within compile compile.RO / compile.RO-nolay = {r('compile.RO','compile.RO-nolay')}", flush=True)
    print(f"  fusion+layout, NO graph      compile.default / eager      = {r('compile.default','eager')}", flush=True)
    print(f"  fusion only (no graph,no lay) compile.default-nolay / eager = {r('compile.default-nolay','eager')}", flush=True)


if __name__ == "__main__":
    main()
