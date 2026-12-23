"""BatchNorm correctness of a DDP engine against PyTorch DDP.

With BatchNorm every rank normalizes with its own batch statistics, so DDP gradients cannot match single-GPU
training. PyTorch DDP behaves the same way, so the check compares the loss curve of the engine under test with
PyTorch DDP at the same world size, from the same initial weights, on the same per-rank data in the same order:

    python ddp_bn_parity.py --mode dump --model resnet18 --world-size 4 --local-batch 32 --dir D
    torchrun --standalone --nproc-per-node=4 ddp_bn_parity.py --mode train --dir D --label pytorch-a \\
        --steps 200 --csv-out losses.csv
    python ddp_bn_parity.py --mode compare --csv-out losses.csv --reference pytorch-a

dump: seed-0 parameters and BatchNorm running statistics, and K fixed global batches of world-size x
local-batch images, in the benchmarks/tcparity format (raw little-endian float32 .bin files, manifests
params.txt and buffers.txt, labels stored as float32). Rank r trains on rows [r * B, (r + 1) * B) of batch
k = step mod K, so the ChAI prototype (proto_ddp_parity --testName=bnparity) reads the same data.
train: DDP with broadcast_buffers (rank 0's BatchNorm statistics before every forward, like ChAI's NativeDDP),
per-GPU statistics, cross-entropy, Adam lr 1e-3 on the per-tensor path ChAI matches (foreach=False,
fused=False; --adam-impl foreach or fused selects PyTorch's other paths), TF32 off, NCHW.
Every rank appends one row per step: label, rank, step, local loss (repr and float.hex), source_hash.
compare: for every label, the largest relative difference of the per-rank loss from the reference label
over all ranks and steps, the number of identical values, and the first step over 1e-4. Rows from other
engines (the ChAI prototype writes label chai) can be appended to the same CSV. --summary-out writes one row
per label that adds the median and 90th percentile of the relative difference, the largest one at step 1
(after one optimizer step), and the mean loss over all ranks in four equal windows of steps.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "harness"))

COLUMNS = ["label", "engine", "world_size", "rank", "step", "loss", "loss_hex", "source_hash", "job_id"]
LOADABLE_BUFFERS = ("running_mean", "running_var")


def save_bin(path, array):
    np.ascontiguousarray(array, dtype="<f4").tofile(path)


def model_arguments(arguments):
    return argparse.Namespace(model=arguments.model, num_classes=10, cifar=1, img_h=32, img_w=32, alex_pool=6,
                              vocab=256, emb_dim=256, hidden=512, num_layers=2, n_head=8, dim_ff=1024, max_len=512)


def dump(arguments):
    import torch
    from models import build_model
    torch.manual_seed(0)
    model = build_model(model_arguments(arguments))
    directory = Path(arguments.dir)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "params.txt", "w") as manifest:
        for name, parameter in model.named_parameters():
            save_bin(directory / f"{name}.bin", parameter.detach().cpu().numpy())
            manifest.write(name + " " + " ".join(str(s) for s in parameter.shape) + "\n")
    with open(directory / "buffers.txt", "w") as manifest:
        for name, buffer in model.named_buffers():
            if name.split(".")[-1] in LOADABLE_BUFFERS:
                save_bin(directory / f"{name}.bin", buffer.detach().cpu().numpy())
                manifest.write(name + " " + " ".join(str(s) for s in buffer.shape) + "\n")
    generator = torch.Generator(device="cpu").manual_seed(4321)
    global_batch = arguments.world_size * arguments.local_batch
    for k in range(arguments.num_batches):
        images = torch.randn(global_batch, 3, 32, 32, generator=generator)
        labels = torch.randint(0, 10, (global_batch,), generator=generator)
        save_bin(directory / f"xb_{k}.bin", images.numpy())
        save_bin(directory / f"yb_{k}.bin", labels.numpy())
    (directory / "batches.txt").write_text(f"{arguments.num_batches}\n")
    json.dump(vars(arguments), open(directory / "config.json", "w"), indent=2)
    print(f"[dump] {arguments.model}: {sum(1 for _ in model.parameters())} parameter tensors, "
          f"{arguments.num_batches} global batches of {global_batch} -> {directory}")


def train(arguments):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from models import build_model
    from source_hash import source_hash

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    directory = Path(arguments.dir)
    config = json.loads((directory / "config.json").read_text())
    if config["world_size"] != world:
        raise SystemExit(f"dump was made for world size {config['world_size']}, running with {world}")
    device = torch.device("cuda", local_rank)
    model = build_model(model_arguments(argparse.Namespace(model=config["model"])))
    state = model.state_dict()
    for manifest_name in ("params.txt", "buffers.txt"):
        for line in (directory / manifest_name).read_text().splitlines():
            if not line.strip():
                continue
            name, *shape = line.split()
            values = np.fromfile(directory / f"{name}.bin", dtype="<f4").reshape([int(s) for s in shape])
            state[name].copy_(torch.from_numpy(values.copy()))
    model.load_state_dict(state)
    model = model.to(device)
    model.train()
    ddp = DDP(model, device_ids=[local_rank], broadcast_buffers=True)
    implementation = {"forloop": {"foreach": False, "fused": False}, "foreach": {"foreach": True, "fused": False},
                      "fused": {"foreach": False, "fused": True}}[arguments.adam_impl]
    optimizer = torch.optim.Adam(ddp.parameters(), lr=1e-3, **implementation)
    batch_count = int((directory / "batches.txt").read_text().split()[0])
    local_batch, global_batch = config["local_batch"], config["local_batch"] * world
    batches = []
    for k in range(batch_count):
        images = np.fromfile(directory / f"xb_{k}.bin", dtype="<f4").reshape(global_batch, 3, 32, 32)
        labels = np.fromfile(directory / f"yb_{k}.bin", dtype="<f4").astype(np.int64)
        rows = slice(rank * local_batch, (rank + 1) * local_batch)
        batches.append((torch.from_numpy(images[rows].copy()).to(device), torch.from_numpy(labels[rows].copy()).to(device)))
    losses = []
    for step in range(arguments.steps):
        images, labels = batches[step % batch_count]
        optimizer.zero_grad(set_to_none=False)
        loss = torch.nn.functional.cross_entropy(ddp(images), labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    hash_value = source_hash()
    # ranks append in turn, so rows never interleave
    for writer_rank in range(world):
        if rank == writer_rank:
            path = Path(arguments.csv_out)
            is_new = not path.exists()
            with open(path, "a", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=COLUMNS)
                if is_new:
                    writer.writeheader()
                for step, value in enumerate(losses):
                    writer.writerow({"label": arguments.label, "engine": f"pytorch-ddp-{arguments.adam_impl}",
                                     "world_size": world, "rank": rank, "step": step, "loss": repr(value),
                                     "loss_hex": value.hex(), "source_hash": hash_value,
                                     "job_id": os.environ.get("SLURM_JOB_ID", "")})
        dist.barrier()
    if rank == 0:
        print(f"BN PARITY RUN {arguments.label}: {arguments.steps} steps, rank 0 first loss {losses[0]!r}, "
              f"last loss {losses[-1]!r}", flush=True)
    dist.destroy_process_group()


def compare(arguments):
    with open(arguments.csv_out, newline="") as source:
        rows = list(csv.DictReader(source))
    runs = {}
    for row in rows:
        runs.setdefault(row["label"], {})[(int(row["rank"]), int(row["step"]))] = row
    reference = runs.get(arguments.reference)
    if reference is None:
        raise SystemExit(f"no {arguments.reference} rows in {arguments.csv_out}")
    for label, values in sorted(runs.items()):
        if label == arguments.reference:
            continue
        identical = 0
        largest = 0.0
        largest_at = None
        first_over = None
        for key in sorted(values):
            if key not in reference:
                continue
            reference_value = float(reference[key]["loss"])
            difference = abs(float(values[key]["loss"]) - reference_value) / max(abs(reference_value), 1e-30)
            # by value: ChAI's rows carry exact 17-digit values and no hex
            identical += float(values[key]["loss"]) == reference_value
            if difference > largest:
                largest, largest_at = difference, key
            if difference > 1e-4 and (first_over is None or key[1] < first_over[1]):
                first_over = key
        compared = sum(1 for key in values if key in reference)
        print(f"BN PARITY {label} vs {arguments.reference}: {compared} rank-steps, {identical} bit-identical, "
              f"largest relative loss difference {largest:.3e} at (rank, step) {largest_at}, "
              f"first step over 1e-4: {first_over[1] if first_over else 'none'}")
    if arguments.summary_out:
        write_summary(arguments, runs, reference)
    return 0


SUMMARY_COLUMNS = ["label", "reference", "label_source_hash", "label_job_id", "rank_steps", "identical",
                   "first_step_over_1e-4", "rel_diff_median", "rel_diff_p90", "rel_diff_max", "max_rank", "max_step",
                   "step1_rel_diff_max", "window_steps", "mean_loss_window1", "mean_loss_window2",
                   "mean_loss_window3", "mean_loss_window4", "summary_source_hash"]


def write_summary(arguments, runs, reference):
    from harness_common import quantile
    from source_hash import source_hash
    last_step = max(step for _, step in reference)
    window_size = (last_step + 1) // 4
    windows = [(index * window_size, (index + 1) * window_size if index < 3 else last_step + 1) for index in range(4)]
    hash_value = source_hash()
    output_rows = []
    for label, values in sorted(runs.items(), key=lambda item: (item[0] != arguments.reference, item[0])):
        first_row = next(iter(values.values()))
        row = {"label": label, "reference": arguments.reference, "label_source_hash": first_row["source_hash"],
               "label_job_id": first_row["job_id"], "summary_source_hash": hash_value,
               "window_steps": " ".join(f"{start}-{end - 1}" for start, end in windows)}
        for index, (start, end) in enumerate(windows, start=1):
            window = [float(value["loss"]) for (rank, step), value in values.items() if start <= step < end]
            row[f"mean_loss_window{index}"] = f"{sum(window) / len(window):.6f}" if window else ""
        if label != arguments.reference:
            differences = []
            for key in sorted(values):
                if key in reference:
                    reference_value = float(reference[key]["loss"])
                    differences.append((abs(float(values[key]["loss"]) - reference_value)
                                        / max(abs(reference_value), 1e-30), key))
            ordered = sorted(value for value, _ in differences)
            largest, largest_at = max(differences)
            over = [key[1] for value, key in differences if value > 1e-4]
            step_one = [value for value, key in differences if key[1] == 1]
            row.update({"rank_steps": len(differences),
                        "identical": sum(1 for key in values if key in reference
                                         and float(values[key]["loss"]) == float(reference[key]["loss"])),
                        "first_step_over_1e-4": min(over) if over else "none",
                        "rel_diff_median": f"{quantile(ordered, 0.5):.6g}", "rel_diff_p90": f"{quantile(ordered, 0.9):.6g}",
                        "rel_diff_max": f"{largest:.6g}", "max_rank": largest_at[0], "max_step": largest_at[1],
                        "step1_rel_diff_max": f"{max(step_one):.6g}" if step_one else ""})
        output_rows.append(row)
    with open(arguments.summary_out, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["dump", "train", "compare"])
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--dir", default="")
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--local-batch", type=int, default=32)
    parser.add_argument("--num-batches", type=int, default=50)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--label", default="pytorch-a")
    parser.add_argument("--adam-impl", choices=["forloop", "foreach", "fused"], default="forloop")
    parser.add_argument("--csv-out", default="")
    parser.add_argument("--reference", default="pytorch-a")
    parser.add_argument("--summary-out", default="")
    arguments = parser.parse_args()
    if arguments.mode == "dump":
        dump(arguments)
    elif arguments.mode == "train":
        train(arguments)
    else:
        return compare(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
