"""Program adapters and launch adapters: the only place that knows each program's flag spelling.

A run is described by contract fields; an adapter turns them into one command line.
Adding an engine means adding a program entry here that honors the output contract.
"""

import re
import shlex
from pathlib import Path

from harness_common import HARNESS_DIR, PYTHON, ROOT, TORCHRUN

CHAI_BINARY = ROOT / "build" / "bench_models_ddp"
# Chapel-driven DDP: Chapel's launcher starts <name>_real, one per node
CHAPEL_DDP_LAUNCHER = ROOT / "dist_paper" / "proto" / "build" / "bench_chapel_ddp"
CHAPEL_DDP_BINARY = ROOT / "dist_paper" / "proto" / "build" / "bench_chapel_ddp_real"
BIND_RANK = HARNESS_DIR / "bind_rank.py"
PYTORCH_SCRIPT = ROOT / "benchmarks" / "pytorch" / "bench_models_ddp.py"

MODEL_FIELDS = ["model", "per_gpu_batch", "seq_len", "vocab", "emb_dim", "n_head", "num_layers", "dim_ff",
                "max_len", "img_h", "img_w", "num_classes", "cifar"]

CHAI_MODEL_FLAGS = {
    "model": "Model", "per_gpu_batch": "Batch", "seq_len": "SeqLen", "vocab": "Vocab", "emb_dim": "EmbDim",
    "n_head": "NHead", "num_layers": "NumLayers", "dim_ff": "DimFf", "max_len": "MaxLen",
    "img_h": "ImgH", "img_w": "ImgW", "num_classes": "NumClasses", "cifar": "Cifar",
}
CHAI_OPTION_FLAGS = {
    "channels_last": "ChannelsLast", "fuse_ops": "FuseOps", "adam_mode": "AdamMode", "bucket_cap_mb": "BucketCapMB",
    "init_dir": "InitDir", "loss_csv_out": "LossCsvOut", "loss_steps": "LossSteps",
}
PYTORCH_MODEL_FLAGS = {
    "model": "--model", "per_gpu_batch": "--batch", "seq_len": "--seq", "vocab": "--vocab",
    "emb_dim": "--emb-dim", "n_head": "--n-head", "num_layers": "--num-layers", "dim_ff": "--dim-ff",
    "max_len": "--max-len", "img_h": "--img-h", "img_w": "--img-w", "num_classes": "--num-classes",
    "cifar": "--cifar",
}
# boolean options become bare flags when true
PYTORCH_SWITCHES = {
    "channels_last": "--channels-last", "static_graph": "--static-graph",
    "grad_as_bucket_view": "--grad-as-bucket-view", "matmul_linear": "--matmul-linear",
}
PYTORCH_VALUE_OPTIONS = {"adam_mode": "--adam-mode", "bucket_cap_mb": "--bucket-cap-mb", "init_dir": "--init-dir",
                         "loss_csv_out": "--loss-csv-out", "loss_steps": "--loss-steps"}
# torch._dynamo.config.optimize_ddp modes; 1 and 0 are accepted as ddp_optimizer and no_optimization
OPTIMIZE_DDP_MODES = {"ddp_optimizer", "python_reducer", "no_optimization"}

PROGRAMS = {
    "chai": {"engines": {"c10d", "native", "chapel"},
             "launchers": {"chapel-threads", "torchrun", "srun-torchrun", "chapel-multilocale"},
             "modes": {"eager", "graphs"}},
    "pytorch": {"engines": {"ddp"}, "launchers": {"torchrun", "srun-torchrun"},
                "modes": {"eager", "graphs", "compile"}},
}
# launchers that bind every process to its cores (bind_rank.py) and can span nodes
BINDING_LAUNCHERS = {"srun-torchrun", "chapel-multilocale"}
# Chapel's launcher copies its whole environment to every node on a command line, so it gets only these
MULTILOCALE_VARIABLES = {"HOME", "USER", "LOGNAME", "PATH", "LD_LIBRARY_PATH", "LANG"}
MULTILOCALE_PREFIXES = ("CHPL_RT_", "CHPL_LAUNCHER_", "GASNET_", "OMP_", "QT_", "NCCL_", "TORCH_", "CHAI_")


def program_source(run):
    """The binary or script that identifies the program of a run (program_sha256)."""
    if run.get("test_program"):
        return run["test_program"]
    if run["program"] == "pytorch":
        return PYTORCH_SCRIPT
    return CHAPEL_DDP_BINARY if run["engine"] == "chapel" else CHAI_BINARY


def is_true(value):
    return str(value).lower() in ("1", "true", "yes", "on")


def chapel_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def chai_arguments(run, csv_path, step_csv_path):
    arguments = []
    for field, flag in CHAI_MODEL_FLAGS.items():
        if field in run["model_fields"]:
            arguments.append(f"-s{flag}={chapel_value(run['model_fields'][field])}")
    for option, value in run["options"].items():
        if option not in CHAI_OPTION_FLAGS:
            raise SystemExit(f"chai: unsupported option {option}")
        if option in ("channels_last", "fuse_ops"):
            value = is_true(value)
        arguments.append(f"-s{CHAI_OPTION_FLAGS[option]}={chapel_value(value)}")
    arguments += [
        f"-sEngine={run['engine']}",
        f"-sGraphs={'true' if run['mode'] == 'graphs' else 'false'}",
        f"-sWarmupIters={run['warmup']}", f"-sNumIters={run['iters']}", f"-sSeed={run['seed']}",
        f"-sCsvOut={csv_path}", f"-sStepCsvOut={step_csv_path}",
    ]
    return arguments


def pytorch_arguments(run, csv_path, step_csv_path):
    arguments = []
    for field, flag in PYTORCH_MODEL_FLAGS.items():
        if field in run["model_fields"]:
            value = run["model_fields"][field]
            arguments += [flag, str(int(value) if isinstance(value, bool) else value)]
    optimize_ddp_mode = None
    compiled_autograd = False
    cudagraph_trees = True
    cudagraph_mark_step = False
    for option, value in run["options"].items():
        if option in PYTORCH_SWITCHES:
            if is_true(value):
                arguments.append(PYTORCH_SWITCHES[option])
        elif option in PYTORCH_VALUE_OPTIONS:
            arguments += [PYTORCH_VALUE_OPTIONS[option], str(value)]
        elif option == "optimize_ddp":
            if str(value) in OPTIMIZE_DDP_MODES:
                optimize_ddp_mode = str(value)
            else:
                optimize_ddp_mode = "ddp_optimizer" if is_true(value) else "no_optimization"
        elif option == "compiled_autograd":
            compiled_autograd = is_true(value)
        elif option == "cudagraph_trees":
            cudagraph_trees = is_true(value)
        elif option == "cudagraph_mark_step":
            cudagraph_mark_step = is_true(value)
        elif option == "fuse_ops":
            continue
        else:
            raise SystemExit(f"pytorch: unsupported option {option}")
    if run["mode"] == "graphs":
        # set_to_none, as ChAI Graphs does (benchmarks/scaling/ddp_sweep_body.sh)
        arguments += ["--cuda-graph", "--graph-set-to-none"]
    elif run["mode"] == "compile":
        arguments += ["--compile", "--compile-mode", run["compile_mode"] or "default"]
        if optimize_ddp_mode is not None:
            arguments += ["--optimize-ddp", optimize_ddp_mode]
        if compiled_autograd:
            arguments.append("--compiled-autograd")
        if not cudagraph_trees:
            arguments.append("--no-cudagraph-trees")
        if cudagraph_mark_step:
            arguments.append("--cudagraph-mark-step")
    arguments += ["--warmup", str(run["warmup"]), "--iters", str(run["iters"]), "--seed", str(run["seed"]),
                  "--csv-out", str(csv_path), "--step-csv-out", str(step_csv_path)]
    return arguments


def check_supported(run):
    program = PROGRAMS.get(run["program"])
    if program is None:
        raise SystemExit(f"unknown program {run['program']}")
    for field, allowed in (("engine", program["engines"]), ("launcher", program["launchers"]),
                           ("mode", program["modes"])):
        if run[field] not in allowed:
            raise SystemExit(f"{run['program']}: {field} {run[field]} not supported (allowed: {sorted(allowed)})")
    if run["precision"] != "fp32" or run["strategy"] != "ddp":
        raise SystemExit("harness: precision fp32 and strategy ddp only")
    if (run["engine"] == "chapel") != (run["launcher"] == "chapel-multilocale"):
        raise SystemExit("engine chapel (Chapel-driven DDP) runs under chapel-multilocale, and nothing else does")
    if run["engine"] == "chapel" and run["mode"] != "eager":
        raise SystemExit("Chapel-driven DDP is eager only")
    if run["launcher"] not in BINDING_LAUNCHERS and run["nodes"] != 1:
        raise SystemExit(f"launcher {run['launcher']} runs on one node only")
    if run["launcher"] in BINDING_LAUNCHERS and not run["cores_per_gpu"]:
        raise SystemExit(f"launcher {run['launcher']} needs --cores-per-gpu")
    if run["gpus"] % run["nodes"] != 0:
        raise SystemExit(f"{run['gpus']} GPUs do not divide over {run['nodes']} nodes")


def build_command(run, csv_path, step_csv_path):
    """Returns the command (list of strings) for one run, after checking the combination is supported."""
    check_supported(run)
    gpus = run["gpus"]
    if run["program"] == "chai":
        arguments = chai_arguments(run, csv_path, step_csv_path)
        program = ["--no-python", str(CHAI_BINARY)]
    else:
        arguments = pytorch_arguments(run, csv_path, step_csv_path)
        program = [str(PYTORCH_SCRIPT)]
    if run["launcher"] == "chapel-threads":
        return [str(CHAI_BINARY), *arguments, f"-sNGPUs={gpus}"]
    if run["launcher"] == "chapel-multilocale":
        return multilocale_command(run, CHAPEL_DDP_LAUNCHER, arguments)
    if run["launcher"] == "torchrun":
        return [str(TORCHRUN), "--standalone", f"--nproc-per-node={gpus}", *program, *arguments]
    ranked_program = [str(CHAI_BINARY)] if run["program"] == "chai" else [str(PYTHON), "-u", str(PYTORCH_SCRIPT)]
    return srun_torchrun_command(run, ranked_program, arguments)


def multilocale_command(run, launcher, arguments):
    """Chapel's own launcher: one locale per node."""
    return [str(launcher), "-nl", str(run["nodes"]), *arguments, f"-sgpusPerLocale={run['gpus'] // run['nodes']}"]


def srun_torchrun_command(run, ranked_program, arguments):
    """One torchrun agent per node, static rendezvous on the first node; every rank bound to its cores."""
    gpus_per_node = run["gpus"] // run["nodes"]
    agent = [str(TORCHRUN), f"--nnodes={run['nodes']}", "--node-rank=SLURM_NODEID_HERE",
             f"--nproc-per-node={gpus_per_node}", f"--master-addr={run['hosts'][0]}",
             f"--master-port={run['port']}", "--no-python", str(BIND_RANK), *ranked_program, *arguments]
    agent_line = "exec " + shlex.join(agent).replace("SLURM_NODEID_HERE", "$SLURM_NODEID")
    # --ntasks: without it srun takes the job's task count, also for a run on fewer nodes than the job has
    return ["srun", f"--nodes={run['nodes']}", f"--ntasks={run['nodes']}", f"--nodelist={','.join(run['hosts'])}",
            "--ntasks-per-node=1",
            f"--cpus-per-task={run['node_cores']}", "--cpu-bind=none", "--kill-on-bad-exit=1",
            f"--job-name={run['step_name']}", "bash", "-c", agent_line]


def build_environment(run, base, extra):
    """The program's environment: the same thread policy for every launcher, then the run's own variables."""
    environment = dict(base)
    if run["launcher"] in BINDING_LAUNCHERS:
        # cores of one process: one GPU's share under torchrun, the share of all its GPUs for one locale per node
        process_gpus = run["gpus"] // run["nodes"] if run["launcher"] == "chapel-multilocale" else 1
        environment.update({
            "CHAI_CORES_PER_GPU": str(run["cores_per_gpu"]), "CHAI_PROCESS_GPUS": str(process_gpus),
            "CHPL_RT_NUM_THREADS_PER_LOCALE": str(run["cores_per_gpu"] * process_gpus), "OMP_NUM_THREADS": "1",
            "CHAI_NCCL_TIMEOUT_SECONDS": str(max(60, run["timeout"] - 60)),
            # PyTorch's recipe for CUDA graphs with DDP needs 0: the watchdog must not query events during a capture
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0" if run["mode"] == "graphs" else "1",
        })
    if run["launcher"] == "chapel-multilocale":
        environment.update({
            "GASNET_IBV_SPAWNER": "ssh", "GASNET_SSH_SERVERS": " ".join(run["hosts"]),
            "GASNET_SSH_OPTIONS": "-o BatchMode=yes -o StrictHostKeyChecking=no",
            "GASNET_PHYSMEM_MAX": "48G", "GASNET_PHYSMEM_NOPROBE": "1", "CHPL_RT_MAX_HEAP_SIZE": "16g",
            "CHPL_LAUNCHER_REAL_WRAPPER": str(BIND_RANK),
        })
    environment.update(extra)
    if run["launcher"] == "chapel-multilocale":
        environment = {name: value for name, value in environment.items()
                       if name in MULTILOCALE_VARIABLES or name.startswith(MULTILOCALE_PREFIXES)}
    return environment


def fill_program_metadata(run, program_row):
    """Fills provenance the program cannot know: the version files of the libtorch tree ChAI loaded."""
    if run["program"] == "chai":
        # the tree that holds the libtorch_cuda.so the run mapped (tree/lib/libtorch_cuda.so)
        mapped_path = program_row.get("libtorch_cuda_path", "")
        libtorch_tree = Path(mapped_path).parent.parent if mapped_path else ROOT / "libtorch_cuda"
        version_file = libtorch_tree / "build-version"
        if not program_row.get("libtorch_version") and version_file.exists():
            program_row["libtorch_version"] = version_file.read_text().strip()
        # build-hash holds build paths, then the commit; keep the commit only
        hash_file = libtorch_tree / "build-hash"
        if not program_row.get("libtorch_git") and hash_file.exists():
            commits = re.findall(r"\b[0-9a-f]{40}\b", hash_file.read_text())
            program_row["libtorch_git"] = commits[-1] if commits else ""
    return program_row
