"""PyTorch twin of benchmarks/chai/bench_models.chpl: same models, step and output lines.
CHAI_SKIP_FWD=1 skips the forward-only timing. CHAI_PROFILE_RANGE=1 wraps the
timed steps in cudaProfilerStart/Stop."""

import argparse
import statistics
import os
import time
import torch

from models import build_model


def report(name, times_us):
    times_us.sort()
    mean = statistics.mean(times_us)
    std = statistics.stdev(times_us) if len(times_us) > 1 else 0.0
    p50 = times_us[len(times_us) // 2]
    p95 = times_us[(len(times_us) * 95) // 100]
    print(f"{name} mean={mean:9.2f} us  std={std:9.2f} us  "
          f"p50={p50:9.2f} us  p95={p95:9.2f} us", flush=True)
    return mean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "alexnet", "lstm", "gru", "gpt",
                            "vgg11", "vgg13", "vgg16", "vgg19",
                            "resnet18", "resnet34", "resnet101", "resnet152",
                            "lenet5", "densenet121", "squeezenet", "googlenet", "nin",
                            "mlp", "vit", "mlpmixer", "bert"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=0)
    # vision
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=6)
    p.add_argument("--vgg-pool", type=int, default=7)
    p.add_argument("--vgg-bn", type=int, default=1)
    # sequence
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--vocab", type=int, default=256)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--dim-ff", type=int, default=1024)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    # Optimizer axis. ChAI's bridge_adam_create wraps the libtorch C++
    # torch::optim::Adam (per-tensor loop); its bridge_fused_adam_create calls
    # at::_fused_adam_ (one fused kernel for all params). Matching modes:
    #   matched -> torch.optim.Adam(foreach=False, fused=False)  (= ChAI pertensor)
    #   default -> torch.optim.Adam()  (PyTorch picks foreach multi-tensor on CUDA)
    #   fused   -> torch.optim.Adam(fused=True)  (= ChAI fused; same _fused_adam_ kernel)
    p.add_argument("--adam-mode", default="default",
                   choices=["default", "matched", "fused"])
    # torch.compile axis: --compile wraps the model; --compile-mode default|
    # reduce-overhead (CUDA Graphs, the counterpart of ChAI Graphs)|max-autotune.
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="reduce-overhead",
                   choices=["default", "reduce-overhead", "max-autotune"])
    args = p.parse_args()

    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)

    dev = torch.device(args.device)
    _sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    is_seq = args.model in ("lstm", "gru", "gpt", "bert")
    is_vision = not is_seq

    model = build_model(args).to(dev)
    model.train()
    if args.adam_mode == "matched":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, foreach=False, fused=False)
    elif args.adam_mode == "fused":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    if args.compile:
        model = torch.compile(model, mode=args.compile_mode)
    n_params = sum(p.numel() for p in model.parameters())
    n_param_tensors = sum(1 for _ in model.parameters())
    print(f"params={n_param_tensors} ({n_params} scalars)", flush=True)

    if is_vision:
        x = torch.randn(args.batch, 3, args.img_h, args.img_w, device=dev)
        target = torch.arange(args.batch, device=dev) % args.num_classes
        units = args.batch
        unit_label = "img/s"
    else:
        x = torch.arange(args.batch * args.seq, device=dev).reshape(args.batch, args.seq) % args.vocab
        target = (torch.arange(args.batch * args.seq, device=dev)) % args.vocab
        units = args.batch * args.seq
        unit_label = "tok/s"

    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]

    def forward():
        if amp_dtype is not None:
            with torch.autocast(device_type=dev.type, dtype=amp_dtype):
                return model(x)
        return model(x)

    def loss_of(logits):
        if is_vision:
            return torch.nn.functional.cross_entropy(logits, target)
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target)

    def step_iter():
        opt.zero_grad(set_to_none=True)
        logits = forward()
        loss = loss_of(logits.float())
        loss.backward()
        opt.step()

    name = {"resnet50": "ResNet50", "alexnet": "AlexNet",
            "lstm": "LSTM", "gru": "GRU", "gpt": "GPT"}.get(args.model, args.model)

    for _ in range(args.warmup):
        step_iter()
    _sync()

    fwd_t = []
    for _ in range(args.iters if os.environ.get("CHAI_SKIP_FWD") != "1" else 0):
        _sync(); t0 = time.perf_counter()
        with torch.no_grad():
            _ = forward()
        _sync(); t1 = time.perf_counter()
        fwd_t.append((t1 - t0) * 1e6)
    step_t = []
    prof = os.environ.get("CHAI_PROFILE_RANGE") == "1"   # nsys --capture-range=cudaProfilerApi
    if prof:
        torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.iters):
        _sync(); t0 = time.perf_counter()
        step_iter()
        _sync(); t1 = time.perf_counter()
        step_t.append((t1 - t0) * 1e6)
    if prof:
        torch.cuda.cudart().cudaProfilerStop()

    f_mean = report(f"{name} forward only", fwd_t) if fwd_t else float("nan")
    s_mean = report(f"{name} training step (fwd+bwd+opt)", step_t)
    print(f"{name} throughput: train={units * 1e6 / s_mean:9.2f} {unit_label}  "
          f"fwd={units * 1e6 / f_mean:9.2f} {unit_label}", flush=True)


if __name__ == "__main__":
    main()
