"""Per-step loss of a fixed-seed DDP run, to compare two libtorch builds.

    torchrun --standalone --nproc-per-node=4 libtorch_parity.py --preset gpt85m --label stock-a \
        --steps 20 --csv-out parity.csv
    python libtorch_parity.py --compare parity.csv

The model, synthetic inputs, Adam(lr=1e-3, fused) and channels-last setting are those of bench_models_ddp.py
with the harness presets (benchmarks/harness/presets.json). Deterministic algorithms are on, so two runs on the
same build should agree bit for bit; a stock-against-stock pair gives the run-to-run floor. Rank 0 appends one
row per step (the loss as a float and as float.hex) and one row with the parameter sum after the last step.

--compare prints, per preset and label, the number of bit-identical steps against the reference label and the
largest relative loss difference, and PARITY PASS if every label is within --tolerance of the reference.
"""

import os

# cuBLAS reads this when its first handle is created; deterministic GEMM reductions need it
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import json
import sys
from pathlib import Path

HARNESS_DIR = Path(__file__).resolve().parents[1] / "harness"
COLUMNS = ["label", "preset", "world_size", "step", "loss", "loss_hex", "libtorch_cuda_path", "ld_preload"]
# bench_models_ddp.py defaults for the fields build_model reads; presets override them
MODEL_DEFAULTS = {"img_h": 32, "img_w": 32, "num_classes": 10, "cifar": 1, "alex_pool": 6, "vocab": 256,
                  "emb_dim": 256, "hidden": 512, "num_layers": 2, "n_head": 8, "dim_ff": 1024, "max_len": 512,
                  "batch": 128, "seq": 128}
PRESET_TO_ARGUMENT = {"per_gpu_batch": "batch", "seq_len": "seq"}


def model_arguments(preset_name):
    preset = json.loads((HARNESS_DIR / "presets.json").read_text())[preset_name]
    fields = dict(MODEL_DEFAULTS)
    for key, value in preset.items():
        fields[PRESET_TO_ARGUMENT.get(key, key)] = int(value) if isinstance(value, bool) else value
    return argparse.Namespace(**fields)


def mapped_library_path(library_name):
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split()
            if len(fields) >= 6 and fields[5].endswith(library_name):
                return fields[5]
    return ""


def run(arguments):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from models import build_model

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    model_fields = model_arguments(arguments.preset)
    is_sequence = model_fields.model in ("lstm", "gru", "gpt", "bert")
    channels_last = not is_sequence

    torch.manual_seed(arguments.seed)
    model = build_model(model_fields).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.train()
    ddp = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.Adam(ddp.parameters(), lr=1e-3, fused=True)
    if is_sequence:
        batch, sequence = model_fields.batch, model_fields.seq
        inputs = torch.arange(batch * sequence, device=device).reshape(batch, sequence) % model_fields.vocab
        target = torch.arange(batch * sequence, device=device) % model_fields.vocab
    else:
        inputs = torch.randn(model_fields.batch, 3, model_fields.img_h, model_fields.img_w, device=device)
        if channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        target = torch.arange(model_fields.batch, device=device) % model_fields.num_classes

    losses = []
    for step in range(arguments.steps):
        optimizer.zero_grad(set_to_none=True)
        logits = ddp(inputs)
        if is_sequence:
            logits = logits.reshape(-1, logits.shape[-1])
        loss = torch.nn.functional.cross_entropy(logits.float(), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    with torch.no_grad():
        parameter_sum = float(sum(parameter.double().sum() for parameter in model.parameters()).item())

    if dist.get_rank() == 0:
        csv_path = Path(arguments.csv_out)
        is_new = not csv_path.exists()
        library_path = mapped_library_path("/libtorch_cuda.so")
        common = {"label": arguments.label, "preset": arguments.preset, "world_size": dist.get_world_size(),
                  "libtorch_cuda_path": library_path, "ld_preload": os.environ.get("LD_PRELOAD", "")}
        with open(csv_path, "a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=COLUMNS)
            if is_new:
                writer.writeheader()
            for step, value in enumerate(losses):
                writer.writerow({**common, "step": step, "loss": repr(value), "loss_hex": value.hex()})
            writer.writerow({**common, "step": "parameter_sum", "loss": repr(parameter_sum),
                             "loss_hex": parameter_sum.hex()})
        print(f"PARITY RUN {arguments.label} {arguments.preset}: {len(losses)} steps, last loss {losses[-1]!r}, "
              f"parameter sum {parameter_sum!r}, libtorch_cuda {library_path}", flush=True)
    dist.destroy_process_group()


def compare(arguments):
    with open(arguments.compare, newline="") as source:
        rows = list(csv.DictReader(source))
    by_run = {}
    for row in rows:
        by_run.setdefault((row["preset"], row["label"]), {})[row["step"]] = row
    failures = []
    for preset in sorted({preset for preset, _ in by_run}):
        reference = by_run.get((preset, arguments.reference))
        if reference is None:
            failures.append(f"{preset}: no {arguments.reference} run")
            continue
        for (other_preset, label), steps in sorted(by_run.items()):
            if other_preset != preset or label == arguments.reference:
                continue
            identical = 0
            largest_relative = 0.0
            for step, row in steps.items():
                reference_row = reference.get(step)
                if reference_row is None:
                    failures.append(f"{preset} {label}: step {step} missing from {arguments.reference}")
                    continue
                identical += row["loss_hex"] == reference_row["loss_hex"]
                reference_value = float(reference_row["loss"])
                difference = abs(float(row["loss"]) - reference_value) / max(abs(reference_value), 1e-30)
                largest_relative = max(largest_relative, difference)
            verdict = "within" if largest_relative <= arguments.tolerance else "OUTSIDE"
            print(f"{preset} {label} vs {arguments.reference}: {identical} of {len(steps)} values bit-identical, "
                  f"largest relative difference {largest_relative:.3e} ({verdict} {arguments.tolerance:g}); "
                  f"libtorch_cuda {next(iter(steps.values()))['libtorch_cuda_path']}")
            if largest_relative > arguments.tolerance:
                failures.append(f"{preset} {label}: {largest_relative:.3e}")
    print("PARITY " + ("PASS" if not failures else "FAIL: " + "; ".join(failures)))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset")
    parser.add_argument("--label")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv-out")
    parser.add_argument("--compare", help="a parity CSV to summarize instead of running")
    parser.add_argument("--reference", default="stock-a")
    # the FP32 gradient tolerance
    parser.add_argument("--tolerance", type=float, default=1e-4)
    arguments = parser.parse_args()
    if arguments.compare:
        return compare(arguments)
    if not (arguments.preset and arguments.label and arguments.csv_out):
        parser.error("--preset, --label and --csv-out are required to run")
    run(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
