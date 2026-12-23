"""Loss parity of the setups before any timed run.

    python loss_parity.py dump --directory /scratch/<user>/chai_loss_parity --presets resnet50 gpt85m bertbase
    python loss_parity.py compare results/<experiment>_parity.csv --job ID --expected N --out results/<name>.csv

dump: writes, per preset, the PyTorch model's initial parameters and BatchNorm statistics (seed 0) and, for vision
models, the input, as raw float32 files that bench_models_ddp.py (--init-dir) and the ChAI programs (-sInitDir) load.
A preset whose meta.json already describes the same dump is kept.

compare: every row of the job ran LossSteps training steps from those weights before its warm-up, with labels that
differ per rank. For each step, the loss averaged over ranks must match the reference (PyTorch DDP with fused Adam):
  step 0          relative difference at most 1e-4 (transformers) or 1e-3 (ResNet-50: TF32 convolutions, fused ops)
  later steps     at most max(1e-3, 3 x PyTorch's own floor up to that step)
The floor is PyTorch DDP with the foreach Adam (configuration --floor): the same arithmetic in another order.
With --average-check (test A), ResNet-50 with ChAI's own engine and with Chapel-driven DDP is compared and reported
in the same way, but a difference over the tolerance does not fail: average_check.py (test C) judges those two.
Writes every step to --out, and per setup the largest differences and the floor to <out>_summary.csv.
A constant factor on the gradients cancels in Adam, so this check cannot see it; gradient_parity.py does.
Exit status 0 only if every expected row is there and every step of every setup passes (but see --average-check).
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from harness_common import HARNESS_DIR, read_rows

STEP_0_TOLERANCE = {"resnet50": 1e-3}
STEP_0_DEFAULT_TOLERANCE = 1e-4
LATER_TOLERANCE = 1e-3
FLOOR_FACTOR = 3
DUMP_SEED = 0
# preset and engine that average_check.py judges instead
AVERAGE_CHECKED = {("resnet50", "native"), ("resnet50", "chapel")}
RESULT_COLUMNS = ["job_id", "preset", "configuration", "world_size", "step", "loss_mean", "reference_loss_mean",
                  "relative_difference", "floor", "tolerance", "passed", "source_hash", "csv_line"]
SUMMARY_COLUMNS = ["job_id", "preset", "configuration", "world_size", "step_0_difference", "step_0_tolerance",
                   "largest_later_difference", "largest_later_step", "floor", "passed", "failed_steps", "judged_by",
                   "source_hash", "csv_line"]


def dump_preset(directory, preset_name):
    sys.path.insert(0, str(HARNESS_DIR.parent / "pytorch"))
    import torch
    from libtorch_parity import model_arguments
    from models import build_model

    directory.mkdir(parents=True, exist_ok=True)
    fields = model_arguments(preset_name)
    meta = {"preset": preset_name, "seed": DUMP_SEED, "torch": torch.__version__, "fields": vars(fields)}
    meta_path = directory / "meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        print(f"LOSS PARITY dump kept: {directory}")
        return
    torch.manual_seed(DUMP_SEED)
    model = build_model(fields)
    # num_batches_tracked is an integer counter that ChAI does not keep
    buffers = [(name, buffer) for name, buffer in model.named_buffers()
               if name.endswith(("running_mean", "running_var"))]
    for manifest_name, tensors in (("params.txt", list(model.named_parameters())), ("buffers.txt", buffers)):
        lines = []
        for name, tensor in tensors:
            tensor.detach().cpu().contiguous().numpy().astype("<f4").tofile(directory / f"{name}.bin")
            lines.append(" ".join([name, *(str(size) for size in tensor.shape)]) + "\n")
        (directory / manifest_name).write_text("".join(lines))
    if fields.model not in ("lstm", "gru", "gpt", "bert"):
        shape = [fields.batch, 3, fields.img_h, fields.img_w]
        torch.randn(shape).numpy().astype("<f4").tofile(directory / "input.bin")
        (directory / "input.shape").write_text(" ".join(str(size) for size in shape))
    # last, so that a dump that stopped halfway is written again
    meta_path.write_text(json.dumps(meta))
    print(f"LOSS PARITY dump written: {directory}")


def read_losses(row):
    path = Path(row["loss_csv_path"])
    if not row["loss_csv_path"] or not path.is_file():
        return None
    with open(path, newline="") as source:
        return [float(line["loss_mean"]) for line in csv.DictReader(source)]


def compare(arguments):
    csv_path = Path(arguments.csv_path)
    if not csv_path.is_file():
        print(f"PARITY: {csv_path} missing")
        return 1
    rows = [(line_number, row) for line_number, row in read_rows(csv_path) if row["job_id"] == arguments.job]
    failures = 0
    if len(rows) != arguments.expected:
        print(f"PARITY: job {arguments.job} wrote {len(rows)} rows, expected {arguments.expected}")
        failures += 1
    results, summary = [], []
    for preset in dict.fromkeys(row["preset"] for _, row in rows):
        runs = {row["configuration"]: (line_number, row, read_losses(row)) for line_number, row in rows
                if row["preset"] == preset}
        missing = [name for name in (arguments.reference, arguments.floor) if name not in runs or not runs[name][2]]
        if missing:
            print(f"PARITY FAIL {preset}: no losses from {', '.join(missing)}")
            failures += 1
            continue
        reference, floor_losses = runs[arguments.reference][2], runs[arguments.floor][2]
        if len(floor_losses) != len(reference):
            print(f"PARITY FAIL {preset}: the floor has {len(floor_losses)} steps, the reference {len(reference)}")
            failures += 1
            continue
        for configuration, (line_number, row, losses) in runs.items():
            if configuration in (arguments.reference, arguments.floor):
                continue
            if row["status"] != "ok" or not losses or len(losses) != len(reference):
                print(f"PARITY FAIL {preset} {configuration}: status {row['status']}, "
                      f"{len(losses or [])} of {len(reference)} losses (log {row['log_path']})")
                failures += 1
                continue
            floor, differences, failed_steps = 0.0, [], []
            for step, (loss, reference_loss) in enumerate(zip(losses, reference)):
                floor = max(floor, abs(floor_losses[step] - reference_loss) / abs(reference_loss))
                difference = abs(loss - reference_loss) / abs(reference_loss)
                tolerance = (STEP_0_TOLERANCE.get(preset, STEP_0_DEFAULT_TOLERANCE) if step == 0
                             else max(LATER_TOLERANCE, FLOOR_FACTOR * floor))
                # written this way round so that a NaN loss fails
                passed = difference <= tolerance
                differences.append(difference)
                if not passed:
                    failed_steps.append(step)
                results.append({"job_id": arguments.job, "preset": preset, "configuration": configuration,
                                "world_size": row["world_size"], "step": step, "loss_mean": f"{loss:.9e}",
                                "reference_loss_mean": f"{reference_loss:.9e}",
                                "relative_difference": f"{difference:.3e}", "floor": f"{floor:.3e}",
                                "tolerance": f"{tolerance:.3e}", "passed": int(passed),
                                "source_hash": row["source_hash"], "csv_line": line_number})
            average_checked = arguments.average_check and (preset, row["engine"]) in AVERAGE_CHECKED
            failures += 1 if failed_steps and not average_checked else 0
            # a NaN counts as the largest difference
            later_step = max(range(1, len(differences)),
                             key=lambda step: math.inf if math.isnan(differences[step]) else differences[step])
            step_0_tolerance = STEP_0_TOLERANCE.get(preset, STEP_0_DEFAULT_TOLERANCE)
            summary.append({"job_id": arguments.job, "preset": preset, "configuration": configuration,
                            "world_size": row["world_size"], "step_0_difference": f"{differences[0]:.3e}",
                            "step_0_tolerance": f"{step_0_tolerance:.0e}",
                            "largest_later_difference": f"{differences[later_step]:.3e}",
                            "largest_later_step": later_step, "floor": f"{floor:.3e}", "passed": int(not failed_steps),
                            "failed_steps": " ".join(str(step) for step in failed_steps),
                            "judged_by": "average_check" if average_checked else "losses",
                            "source_hash": row["source_hash"], "csv_line": line_number})
            verdict = f"FAIL at steps {failed_steps}" if failed_steps else "OK"
            if failed_steps and average_checked:
                verdict = f"MISSED at steps {failed_steps}, judged by average_check.py instead:"
            print(f"PARITY {verdict} {preset} {configuration} on {row['world_size']} GPUs: step 0 difference "
                  f"{differences[0]:.2e} (tolerance {step_0_tolerance:.0e}), largest later {differences[later_step]:.2e} at "
                  f"step {later_step} (tolerance {max(LATER_TOLERANCE, FLOOR_FACTOR * floor):.1e} at the last step), PyTorch's "
                  f"own floor {floor:.2e} ({csv_path.name} line {line_number})")
    if arguments.out and results:
        with open(arguments.out, "w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            writer.writerows(results)
        summary_path = Path(arguments.out).with_name(Path(arguments.out).stem + "_summary.csv")
        with open(summary_path, "w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(summary)
        print(f"wrote {arguments.out} and {summary_path.name}")
    return 1 if failures or not results else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    dump_parser = commands.add_parser("dump")
    dump_parser.add_argument("--directory", required=True)
    dump_parser.add_argument("--presets", nargs="+", required=True)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("csv_path")
    compare_parser.add_argument("--job", required=True)
    compare_parser.add_argument("--expected", type=int, required=True)
    compare_parser.add_argument("--reference", default="pytorch-ddp-eager")
    compare_parser.add_argument("--floor", default="pytorch-ddp-eager-foreach")
    compare_parser.add_argument("--average-check", action="store_true",
                                help="average_check.py judges ResNet-50 with the engines native and chapel")
    compare_parser.add_argument("--out", default="")
    arguments = parser.parse_args()
    if arguments.command == "compare":
        return compare(arguments)
    if not arguments.directory.startswith("/scratch/"):
        raise SystemExit("loss_parity dump: the directory must be under /scratch")
    for preset_name in arguments.presets:
        dump_preset(Path(arguments.directory) / preset_name, preset_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
