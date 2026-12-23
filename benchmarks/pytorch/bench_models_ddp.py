"""PyTorch DistributedDataParallel twin of benchmarks/chai/bench_models_ddp.chpl.

Launch one process per GPU:
    torchrun --standalone --nproc-per-node=N bench_models_ddp.py --model resnet50 --batch 128

--batch is the per-GPU batch (weak scaling: the global batch is N x batch).
Same models (models.py), synthetic inputs, Adam(lr=1e-3) and cross-entropy step
as bench_models.py and the ChAI benchmarks. DDP uses its defaults (25 MB buckets,
broadcast_buffers=True). Modes:
    eager                        DDP, no compilation
    --compile --compile-mode M   torch.compile(DDP(model), mode=M)
    --cuda-graph                 DDP step captured whole with torch.cuda.graph
                                 (the mechanism ChAI Graphs uses)
Each step is timed between device syncs, like the rest of the suite. Each rank
times its own steps, and the reported step time is the per-iteration maximum over
ranks. Rank 0 prints the summary lines, including
"<name> ddp throughput: train=<global units/s>".
"""

import argparse
import csv
import datetime
import importlib
import json
import os
import statistics
import time
from pathlib import Path

import numpy
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from models import build_model

FIRST_STEP_COUNT = 3


def quantile(sorted_values, fraction):
    """Linear interpolation between order statistics (numpy's default); input sorted ascending."""
    last_index = len(sorted_values) - 1
    position = last_index * fraction
    lower_index = int(position)
    upper_index = min(lower_index + 1, last_index)
    weight = position - lower_index
    return sorted_values[lower_index] + weight * (sorted_values[upper_index] - sorted_values[lower_index])


def mapped_library_path(library_name):
    """Full path of the first mapped library whose path contains library_name, from /proc/self/maps."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            if fields and library_name in fields[-1]:
                return fields[-1]
    return ""


def load_initial_tensors(model, directory):
    """Parameters and BatchNorm statistics written by benchmarks/harness/loss_parity.py dump."""
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    with torch.no_grad():
        for manifest_name in ("params.txt", "buffers.txt"):
            for line in (Path(directory) / manifest_name).read_text().splitlines():
                name, *shape = line.split()
                values = numpy.fromfile(Path(directory) / f"{name}.bin", dtype="<f4")
                tensors[name].copy_(torch.from_numpy(values.reshape([int(size) for size in shape])))


def load_input(directory):
    shape = [int(size) for size in (Path(directory) / "input.shape").read_text().split()]
    return torch.from_numpy(numpy.fromfile(Path(directory) / "input.bin", dtype="<f4").reshape(shape))


def matmul_linear(input, weight, bias=None):
    """torch.nn.functional.linear as in libtorch's C++ API, which ChAI calls: a matmul, then the bias, on inputs of more
    than two dimensions, where Python's version does both in one addmm."""
    if input.dim() == 2 and bias is not None:
        return torch.addmm(bias, input, weight.t())
    output = input.matmul(weight.t())
    if bias is not None:
        output += bias
    return output


def write_result_row(args, world, mode, is_seq, units, unit_label, model, ddp, sorted_steps,
                     peak_allocated_mib, peak_reserved_mib, first_steps):
    median_step = quantile(sorted_steps, 0.5)
    mean_step = statistics.mean(sorted_steps)
    nccl_version = ".".join(str(part) for part in torch.cuda.nccl.version())
    if mode == "cuda-graph":
        contract_mode, compile_mode = "graphs", ""
    elif args.compile:
        contract_mode, compile_mode = "compile", args.compile_mode
    else:
        contract_mode, compile_mode = "eager", ""
    compile_options = ""
    if args.compile:
        importlib.import_module("torch._inductor.config")
        compile_options = (f"optimize_ddp={torch._dynamo.config._get_optimize_ddp_mode()};"
                           f"compiled_autograd={int(args.compiled_autograd)};"
                           f"cudagraph_trees={int(torch._inductor.config.triton.cudagraph_trees)};"
                           f"mark_step={int(args.cudagraph_mark_step)}")
    if args.cuda_graph:
        warmup = max(args.warmup, 11)
    else:
        warmup = args.warmup
    # DDP's logging data holds the bucket sizes as a comma-separated string (rebuilt after the first step)
    buckets = ""
    try:
        logging_data = ddp._get_ddp_logging_data()
        bucket_sizes = logging_data.get("rebuilt_bucket_sizes") or logging_data.get("bucket_sizes") or ""
        if bucket_sizes:
            buckets = len([size for size in str(bucket_sizes).split(",") if size.strip()])
    except Exception:
        buckets = ""
    columns = [
        ("program", "pytorch"),
        ("engine", "ddp"),
        ("launch", "torchrun"),
        ("mode", contract_mode),
        ("compile_mode", compile_mode),
        ("compile_options", compile_options),
        ("model", args.model),
        ("world_size", world),
        ("per_gpu_batch", args.batch),
        ("seq_len", args.seq if is_seq else ""),
        ("precision", "fp32"),
        ("strategy", "ddp"),
        ("channels_last", int(args.channels_last)),
        ("fuse_ops", ""),
        ("adam_mode", args.adam_mode),
        ("bucket_cap_mb", args.bucket_cap_mb if args.bucket_cap_mb is not None else 25.0),
        ("static_graph", int(args.static_graph)),
        ("grad_as_bucket_view", int(args.grad_as_bucket_view)),
        ("warmup", warmup),
        ("iters", args.iters),
        ("seed", args.seed),
        ("param_count", sum(q.numel() for q in model.parameters())),
        ("param_tensors", sum(1 for _ in model.parameters())),
        ("buckets", buckets),
        ("step_us_median", median_step),
        ("step_us_p25", quantile(sorted_steps, 0.25)),
        ("step_us_p75", quantile(sorted_steps, 0.75)),
        ("step_us_min", sorted_steps[0]),
        ("step_us_max", sorted_steps[-1]),
        ("step_us_mean", mean_step),
        ("step_us_std", statistics.pstdev(sorted_steps)),
        ("throughput_global", world * units * 1e6 / median_step),
        ("throughput_per_gpu", units * 1e6 / median_step),
        ("throughput_unit", unit_label),
        ("peak_allocated_mib", peak_allocated_mib),
        ("peak_reserved_mib", peak_reserved_mib),
        ("libtorch_version", torch.__version__),
        ("libtorch_git", torch.version.git_version),
        ("nccl_version", nccl_version),
        ("cudnn_version", torch.backends.cudnn.version()),
        ("cuda_runtime_version", torch.version.cuda),
        ("libtorch_cuda_path", mapped_library_path("/libtorch_cuda.so")),
        # read here, never set: libtorch's defaults
        ("tf32_matmul", int(torch.backends.cuda.matmul.allow_tf32)),
        ("tf32_cudnn", int(torch.backends.cudnn.allow_tf32)),
        ("chapel_threads", ""),
        ("libtorch_threads", torch.get_num_threads()),
        *[(f"first_step_us_{index + 1}", value) for index, value in enumerate(first_steps)],
        ("loss_csv_path", args.loss_csv_out),
    ]
    with open(args.csv_out, "w", newline="") as result_file:
        writer = csv.writer(result_file)
        writer.writerow([name for name, _ in columns])
        writer.writerow([value for _, value in columns])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "alexnet", "lstm", "gru", "gpt",
                            "vgg11", "vgg13", "vgg16", "vgg19",
                            "resnet18", "resnet34", "resnet101", "resnet152",
                            "lenet5", "densenet121", "squeezenet", "googlenet", "nin",
                            "mlp", "vit", "mlpmixer", "bert"])
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch", type=int, default=128, help="per-GPU batch")
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=32)
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--cifar", type=int, default=1)
    p.add_argument("--alex-pool", type=int, default=6)
    p.add_argument("--vgg-pool", type=int, default=7)
    p.add_argument("--vgg-bn", type=int, default=1)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--vocab", type=int, default=256)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--dim-ff", type=int, default=1024)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--adam-mode", default="fused", choices=["default", "matched", "fused"])
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--bucket-cap-mb", type=float, default=None)
    p.add_argument("--grad-as-bucket-view", action="store_true",
                   help="DDP(gradient_as_bucket_view=True)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="default",
                   choices=["default", "reduce-overhead", "max-autotune",
                            "max-autotune-no-cudagraphs"])
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--no-optimize-ddp", action="store_true",
                   help="torch._dynamo.config.optimize_ddp=False (one graph, no bucket split)")
    p.add_argument("--graph-set-to-none", action="store_true",
                   help="cuda-graph mode: zero_grad(set_to_none=True) as in the PyTorch CUDA-graph docs "
                        "(grads allocated from the graph pool; no zero fill + accumulate)")
    # torch.compile + DDP diagnosis; --no-optimize-ddp = no_optimization
    p.add_argument("--optimize-ddp", default=None,
                   choices=["ddp_optimizer", "python_reducer", "no_optimization"],
                   help="torch._dynamo.config.optimize_ddp (unset: PyTorch's default, ddp_optimizer)")
    p.add_argument("--compiled-autograd", action="store_true",
                   help="trace backward with compiled autograd (with DDP: needs --optimize-ddp python_reducer)")
    p.add_argument("--no-cudagraph-trees", action="store_true",
                   help="torch._inductor.config.triton.cudagraph_trees=False")
    p.add_argument("--cudagraph-mark-step", action="store_true",
                   help="torch.compiler.cudagraph_mark_step_begin() at the start of every step (the documented "
                        "fix when part of the forward runs outside CUDA graphs)")
    # harness contract: one header and one row, written by rank 0
    p.add_argument("--csv-out", default="")
    # per-step times in microseconds, max over ranks, in step order
    p.add_argument("--step-csv-out", default="")
    # >= 0: torch.manual_seed before building the model
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--static-graph", action="store_true", help="DDP(static_graph=True)")
    # loss parity (benchmarks/harness/loss_parity.py): --loss-steps training steps before the warm-up, their losses
    # in --loss-csv-out. --init-dir holds the initial weights and the vision input shared by every setup. Labels are
    # shifted by the rank, so a missing or wrong gradient average changes the losses.
    p.add_argument("--init-dir", default="")
    p.add_argument("--loss-csv-out", default="")
    p.add_argument("--loss-steps", type=int, default=10)
    # loss parity without ChAI's fused ops; never in a timed run
    p.add_argument("--matmul-linear", action="store_true", help="linear layers computed as in libtorch's C++ API")
    args = p.parse_args()
    if args.matmul_linear:
        if not args.loss_csv_out:
            p.error("--matmul-linear is for loss parity only: it needs --loss-csv-out")
        torch.nn.functional.linear = matmul_linear
    if args.no_optimize_ddp:
        args.optimize_ddp = "no_optimization"
    # read by DDP's constructor, so set before it
    if args.optimize_ddp is not None:
        torch._dynamo.config.optimize_ddp = args.optimize_ddp
    if args.compiled_autograd:
        importlib.import_module("torch._dynamo.compiled_autograd")
    if args.no_cudagraph_trees:
        importlib.import_module("torch._inductor.config")
        torch._inductor.config.triton.cudagraph_trees = False

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    # the harness sets it below its own timeout (also read by bridge/lib/dist.cpp); unset: DDP's default
    nccl_timeout_seconds = int(os.environ.get("CHAI_NCCL_TIMEOUT_SECONDS", "0"))
    if nccl_timeout_seconds > 0:
        dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=nccl_timeout_seconds))
    else:
        dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", local_rank)
    is_seq = args.model in ("lstm", "gru", "gpt", "bert")

    if args.seed >= 0:
        torch.manual_seed(args.seed)
    model = build_model(args)
    if args.init_dir:
        load_initial_tensors(model, args.init_dir)
    model = model.to(dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.train()
    if args.cuda_graph:
        # PyTorch's DDP + CUDA graphs recipe: construct DDP in a side-stream context
        # (its Reducer keeps AccumulateGrad nodes bound to the stream current at
        # construction; the default stream cannot join a capture).
        s0 = torch.cuda.Stream()
        s0.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s0):
            ddp = DDP(model, device_ids=[local_rank], bucket_cap_mb=args.bucket_cap_mb,
                      gradient_as_bucket_view=args.grad_as_bucket_view, static_graph=args.static_graph)
        torch.cuda.current_stream().wait_stream(s0)
    else:
        ddp = DDP(model, device_ids=[local_rank], bucket_cap_mb=args.bucket_cap_mb,
                  gradient_as_bucket_view=args.grad_as_bucket_view, static_graph=args.static_graph)
    if args.adam_mode == "matched":
        opt = torch.optim.Adam(ddp.parameters(), lr=1e-3, foreach=False, fused=False,
                               capturable=args.cuda_graph)
    elif args.adam_mode == "fused":
        opt = torch.optim.Adam(ddp.parameters(), lr=1e-3, fused=True, capturable=args.cuda_graph)
    else:
        opt = torch.optim.Adam(ddp.parameters(), lr=1e-3, capturable=args.cuda_graph)
    net = torch.compile(ddp, mode=args.compile_mode) if args.compile else ddp

    label_shift = rank if args.loss_csv_out else 0
    if is_seq:
        x = torch.arange(args.batch * args.seq, device=dev).reshape(args.batch, args.seq) % args.vocab
        target = (torch.arange(args.batch * args.seq, device=dev) + label_shift) % args.vocab
        units, unit_label = args.batch * args.seq, "tok/s"
    else:
        if args.init_dir:
            x = load_input(args.init_dir).to(dev)
        else:
            x = torch.randn(args.batch, 3, args.img_h, args.img_w, device=dev)
        if args.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        target = (torch.arange(args.batch, device=dev) + label_shift) % args.num_classes
        units, unit_label = args.batch, "img/s"

    stn = (not args.cuda_graph) or args.graph_set_to_none

    def compile_backward_graph(graph_module):
        return torch.compile(graph_module, mode=args.compile_mode)

    def step_iter():
        if args.cudagraph_mark_step:
            torch.compiler.cudagraph_mark_step_begin()
        opt.zero_grad(set_to_none=stn)
        logits = net(x)
        if is_seq:
            logits = logits.reshape(-1, logits.shape[-1])
        loss = torch.nn.functional.cross_entropy(logits.float(), target)
        if args.compiled_autograd:
            with torch._dynamo.compiled_autograd._enable(compile_backward_graph):
                loss.backward()
        else:
            loss.backward()
        opt.step()
        return loss

    if args.loss_csv_out:
        loss_rows = []
        for step_index in range(args.loss_steps):
            local_loss = step_iter().detach().double()
            mean_loss = local_loss.clone()
            dist.all_reduce(mean_loss)
            loss_rows.append([step_index, f"{mean_loss.item() / world:.9e}", f"{local_loss.item():.9e}"])
        if rank == 0:
            with open(args.loss_csv_out, "w", newline="") as loss_file:
                loss_writer = csv.writer(loss_file)
                loss_writer.writerow(["step", "loss_mean", "loss_rank0"])
                loss_writer.writerows(loss_rows)

    # the first steps of the run are timed on their own (first-step columns)
    first_steps = []

    def warm_up(steps):
        for step_index in range(steps):
            if step_index < FIRST_STEP_COUNT:
                torch.cuda.synchronize()
                start = time.perf_counter()
                step_iter()
                torch.cuda.synchronize()
                first_steps.append((time.perf_counter() - start) * 1e6)
            else:
                step_iter()

    if args.cuda_graph:
        # torch.cuda.graph whole-step capture with DDP (PyTorch CUDA-graphs notes):
        # warm up >= 11 eager iterations on a side stream first.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            warm_up(max(args.warmup, 11))
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=stn)
        with torch.cuda.graph(graph):
            step_iter()
        run = graph.replay
    else:
        warm_up(args.warmup)
        run = step_iter
    torch.cuda.synchronize()
    dist.barrier()

    prof = os.environ.get("CHAI_PROFILE_RANGE") == "1"   # nsys --capture-range=cudaProfilerApi
    if prof:
        torch.cuda.cudart().cudaProfilerStart()
    step_t = []
    for _ in range(args.iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        run()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        step_t.append((t1 - t0) * 1e6)
    if prof:
        torch.cuda.cudart().cudaProfilerStop()
    t = torch.tensor(step_t, device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)          # slowest rank per iteration
    step_t = t.tolist()
    if first_steps:
        first = torch.tensor(first_steps, device=dev, dtype=torch.float64)
        dist.all_reduce(first, op=dist.ReduceOp.MAX)
        first_steps = first.tolist()
    # collective: every rank reports its allocator peaks, the maximum is kept
    peaks = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)],
                         device=dev, dtype=torch.float64)
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    peak_allocated_mib, peak_reserved_mib = (int(value // 1048576) for value in peaks.tolist())

    if rank == 0:
        n_params = sum(q.numel() for q in model.parameters())
        mode = ("cuda-graph" if args.cuda_graph else
                f"compile-{args.compile_mode}" if args.compile else "eager")
        if args.step_csv_out:
            with open(args.step_csv_out, "w", newline="") as step_file:
                step_writer = csv.writer(step_file)
                step_writer.writerow(["step", "step_us"])
                for step_index, step_us in enumerate(step_t):
                    step_writer.writerow([step_index, step_us])
        step_t.sort()
        if args.compile:
            counters = {group: dict(values) for group, values in torch._dynamo.utils.counters.items()}
            print("DYNAMO_COUNTERS " + json.dumps(counters, default=str, sort_keys=True), flush=True)
        if args.csv_out:
            write_result_row(args, world, mode, is_seq, units, unit_label, model, ddp, step_t,
                             peak_allocated_mib, peak_reserved_mib, first_steps)
        mean = statistics.mean(step_t)
        std = statistics.stdev(step_t) if len(step_t) > 1 else 0.0
        print(f"ddp world={world} mode={mode} per_gpu_batch={args.batch} "
              f"channels_last={int(args.channels_last)} params={n_params}", flush=True)
        print(f"{args.model} ddp training step mean={mean:9.2f} us  std={std:9.2f} us  "
              f"p50={step_t[len(step_t) // 2]:9.2f} us", flush=True)
        print(f"{args.model} ddp throughput: train={world * units * 1e6 / mean:12.2f} {unit_label}  "
              f"per_gpu={units * 1e6 / mean:10.2f} {unit_label}", flush=True)
    if args.cuda_graph:
        # With NCCL kernels captured in a live graph, destroy_process_group()
        # can block forever at exit. Timing is done, so exit directly.
        torch.cuda.synchronize()
        os._exit(0)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
