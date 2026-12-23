# ChAI: Chapel for AI

ChAI is a library for training and running neural networks in [Chapel](https://chapel-lang.org), a parallel programming language.
This repository is a fork of the original ChAI.
The fork adds a back end built on LibTorch, the C++ library under PyTorch.
Chapel code defines the models and drives training.
LibTorch runs the tensor operations, automatic differentiation and optimizers on the central processing unit (CPU) or on NVIDIA graphics processing units (GPUs).
The [Credits](#credits) section lists what the fork adds to the original project.

## Citation

If you use this work, please cite the paper from the IEEE High Performance Extreme Computing Conference (HPEC) 2026:

```bibtex
@inproceedings{abdelnaby2026chai,
  author    = {Mohamed Abdelnaby and Paul Sathre and Wu-chun Feng},
  title     = {To {ChAI} or Not To {ChAI}: {Chapel}+{AI} for Training and Inference},
  booktitle = {2026 IEEE High Performance Extreme Computing Conference (HPEC)},
  year      = {2026},
  publisher = {IEEE}
}
```

## Requirements

The code was built and tested with these versions on the Virginia Tech Advanced Research Computing (ARC) clusters.

| Component | Version | Needed for |
|---|---|---|
| Operating system | Rocky Linux 9.9, x86_64 | everything |
| GCC | 13.3.0 | the bridge and Chapel |
| CMake | 4.0.3 | configuring the bridge |
| CUDA toolkit | 12.6.0 (nvcc 12.6.20) | the bridge and the fused kernels |
| LibTorch | 2.6.0+cu126, C++11 application binary interface (ABI) | every ChAI program |
| NVIDIA Collective Communications Library (NCCL) | 2.21.5, inside LibTorch | the distributed engines |
| Chapel | 2.8.0 with its bundled LLVM | every ChAI program |
| Global-Address Space Networking (GASNet) | 2025.8.0, bundled with Chapel, InfiniBand verbs (ibv) conduit | the Chapel-driven engine |
| NVIDIA GPU | A100 or A30 (compute capability 8.0), H200 (compute capability 9.0) | GPU runs |
| InfiniBand network | any | runs on more than one node |
| Python | 3.11.3 | PyTorch baselines, data preparation and the harness |
| PyTorch | 2.6.0+cu126 | PyTorch baselines |
| NumPy | 2.4.6 | PyTorch baselines |
| Slurm | any | the `sbatch_*.sh` job scripts |

The job scripts were written for the ARC clusters.
They load compilers with `module load GCCcore/13.3.0 CUDA/12.6.0` and request ARC partitions.
On another cluster, put GCC and CUDA on the `PATH` and edit the `#SBATCH` lines.

## Environment variables

| Variable | Required | Meaning |
|---|---|---|
| `CHAI_ROOT` | yes | Root of this repository. |
| `CHPL_HOME` | yes | The Chapel 2.8.0 installation. |
| `LIBTORCH_DIR` | no | The LibTorch directory. The default is `$CHAI_ROOT/libtorch`. |
| `CHAI_VENV` | for Python | Python virtual environment with `requirements.txt` installed. |
| `CHAI_SCRATCH` | for large data | Directory for datasets and other large files. |
| `SBATCH_ACCOUNT` | for Slurm | Slurm account. Slurm reads this variable itself. |
| `CMAKE` | no | CMake binary used by `chai_build.sh`. |

CMake, `chai_build.sh` and `chai_run.sh` read `LIBTORCH_DIR`.
The other scripts look for LibTorch at `$CHAI_ROOT/libtorch`.
A symbolic link at that path serves both.

## Building

Build on a compute node.
The single-locale Chapel configuration below uses `CHPL_TARGET_CPU=native`.
Programs built that way run only on the CPU type of the build node.

### 1. LibTorch

```bash
wget https://download.pytorch.org/libtorch/cu126/libtorch-cxx11-abi-shared-with-deps-2.6.0%2Bcu126.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.6.0+cu126.zip -d /path/to/libtorch-2.6.0-cu126
export LIBTORCH_DIR=/path/to/libtorch-2.6.0-cu126/libtorch
```

### 2. Chapel 2.8.0

One Chapel installation holds two runtime configurations.
The single-locale configuration runs every program except the Chapel-driven engine.
The multi-locale configuration adds the GPU locale model and GASNet over InfiniBand.
`make` builds the runtime for the configuration set in the environment, so it runs once per configuration.

```bash
wget https://github.com/chapel-lang/chapel/releases/download/2.8.0/chapel-2.8.0.tar.gz
tar xzf chapel-2.8.0.tar.gz
cd chapel-2.8.0
export CHPL_HOME=$PWD
module load GCCcore/13.3.0 CUDA/12.6.0

# single-locale configuration
export CHPL_LLVM=bundled CHPL_TARGET_COMPILER=llvm CHPL_TARGET_CPU=native CHPL_TASKS=qthreads
export CHPL_LOCALE_MODEL=flat CHPL_COMM=none CHPL_LAUNCHER=none
make -j 16

# multi-locale configuration
export CHPL_TARGET_CPU=none
export CHPL_LOCALE_MODEL=gpu CHPL_GPU=nvidia CHPL_GPU_ARCH=sm_80 CHPL_CUDA_PATH=$EBROOTCUDA
export CHPL_COMM=gasnet CHPL_COMM_SUBSTRATE=ibv CHPL_GASNET_SEGMENT=large CHPL_LAUNCHER=slurm-gasnetrun_ibv
make -j 16
```

The CUDA module sets `EBROOTCUDA`.
Without that module, give the CUDA installation directory instead.
H200 GPUs need `CHPL_GPU_ARCH=sm_90`.
`dist_paper/spike/spike_env.sh` sets the multi-locale configuration for the scripts that use it.

### 3. The bridge and the Chapel programs

```bash
export CHAI_ROOT=/path/to/ChAI
export CHPL_HOME=/path/to/chapel-2.8.0
export CHPL_LLVM=bundled CHPL_TARGET_CPU=native
source $CHPL_HOME/util/setchplenv.bash
export CHPL_COMM=none CHPL_LAUNCHER=none
module load GCCcore/13.3.0 CUDA/12.6.0
ln -s $LIBTORCH_DIR $CHAI_ROOT/libtorch
cd $CHAI_ROOT

# configure, then build the bridge objects
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "-DTORCH_CUDA_ARCH_LIST=8.0;9.0"
./chai_build.sh --bridge-only

# compile one program against the bridge
./chai_build.sh test/tiny/handles_smoketest.chpl handles_smoketest --no-bridge
```

Notes on these steps:

- CMake takes `LIBTORCH_DIR` from the environment or from `-DLIBTORCH_DIR=...`.
  If it finds no LibTorch there, it downloads a CPU-only LibTorch.
- During configure, CMake prints `Error: Could not infer CHPL_TARGET_COMPILER`.
  The line comes from Chapel's `printchplenv`, and configure still succeeds.
- The fused kernels in `bridge/lib/fused_ops.cu` are compiled for compute capability 8.0 and 9.0 only.
- A full `cmake --build build` with no target fails at the `vgg` example, because that example's images are not in this repository.
  The steps above build only the `bridge_objs` target, which is what the ChAI programs link against.
- `chai_build.sh <source.chpl> <name>` writes the program to `build/<name>`.
  Without `--no-bridge`, it rebuilds `bridge_objs` first.

The distributed programs have their own build jobs:

| Build job | Builds |
|---|---|
| `benchmarks/harness/sbatch_build_ddp.sh` | `bridge_objs`, `build/ddp_parity` and `build/bench_models_ddp` (engines c10d and native) |
| `dist_paper/proto/sbatch_proto_build.sh` | the Chapel-driven engine programs in `dist_paper/proto/build`, with the multi-locale configuration |
| `dist_paper/parity_diag/sbatch_build_engine_average.sh` | `engine_average`, the gradient-average check of the native engine |

The Python environment:

```bash
python3.11 -m venv $CHAI_VENV
$CHAI_VENV/bin/pip install -r requirements.txt
```

## Running

`chai_run.sh` sets the library path and runs a program.
Programs take Chapel configuration options on the command line, for example `-sDevice=cpu`.
Set `OMP_NUM_THREADS=1` for runs on the CPU, as the harness does for every ChAI process.
Without it, LibTorch's OpenMP threads compete with Chapel's worker threads for the same cores.

### Smoke tests

The smoke tests in `test/tiny` check one part of the bridge each.
A passing test prints `PASSED` or `OK` lines.
A failing check prints a line with `FAIL`.

```bash
./chai_run.sh ./build/handles_smoketest
```

| Test | What it checks | Device |
|---|---|---|
| `handles_smoketest` | Tensor handles, copies and frees. | CPU |
| `autograd_smoketest` | Automatic differentiation and a small training loop. | CPU |
| `layers_smoketest` | Linear, attention and transformer encoder layers. | CPU |
| `ops_smoketest` | Activation, pooling, concatenation and cast operators. | CPU |
| `gpu_smoketest` | Device selection and training on a GPU. | GPU |
| `precision_smoketest` | Mixed-precision paths. The 8-bit floating point path needs a Hopper GPU and is skipped on others. | GPU |
| `vision_smoketest` | ResNet-50 and AlexNet training steps. | GPU by default, `-sDevice=cpu` |
| `sequence_smoketest` | Long short-term memory (LSTM), gated recurrent unit (GRU) and GPT language models. | GPU by default, `-sDevice=cpu` |
| `models_smoketest` | Output shape and a falling loss for each model in the collection. | GPU by default, `-sDevice=cpu` |
| `fusedadam_smoketest` | Fused Adam against per-tensor Adam. | GPU by default |
| `multigpu_smoketest` | One Chapel task per GPU, each with its own current device. | two or more GPUs, `--N=2` |

### Training and inference on one GPU

`benchmarks/chai/bench_models.chpl` times inference (the forward pass alone) and a full training step (forward, backward and optimizer) on synthetic inputs.

```bash
./chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge
./chai_run.sh ./build/bench_models -sModel=resnet50 -sDevice=gpu -sBatch=32
```

`-sModel` takes one of the 22 models:
`resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`, `vgg11`, `vgg13`, `vgg16`, `vgg19`, `alexnet`, `lenet5`, `densenet121`, `squeezenet`, `googlenet`, `nin`, `mlp`, `vit`, `mlpmixer`, `bert`, `gpt`, `lstm` and `gru`.
`-sAdamMode=fused` switches from per-tensor Adam to fused Adam.
`benchmarks/chai/bench_models_graphs.chpl` takes the same models, captures the training step as a CUDA graph and replays it.

`benchmarks/chai/train_resumable.chpl` trains on real data and writes checkpoints.
The preparation scripts download their dataset into `benchmarks/data`, so they need internet access.

```bash
$CHAI_VENV/bin/python benchmarks/data/prep_enwik8.py
./chai_build.sh benchmarks/chai/train_resumable.chpl train_resumable --no-bridge
./chai_run.sh ./build/train_resumable -sModel=gpt -sDataDir=$CHAI_ROOT/benchmarks/data -sMaxSteps=2000
```

`benchmarks/data/prep_cifar10.py` prepares the images for `-sModel=resnet50` and `-sModel=alexnet`.

### Distributed data-parallel training

Three engines implement distributed data-parallel (DDP) training.

| Engine | Code | How it works |
|---|---|---|
| c10d | `bridge/lib/dist.cpp`, `lib/BridgeDist.chpl` | ChAI drives PyTorch's C++ DDP: an NCCL process group and the c10d Reducer. |
| native | `bridge/lib/dist_native.cpp`, `lib/BridgeDist.chpl` (`NativeDDP`) | Chapel assigns gradients to buckets and schedules the all-reduces. The bridge exposes NCCL and per-bucket copies. |
| Chapel-driven | `dist_paper/proto` | Multi-locale Chapel with GPU sublocales owns the topology, the rank numbering, the NCCL bootstrap and the issue order of every all-reduce. The backward pass runs on a C++ thread. |

The c10d and native engines share one program, `build/bench_models_ddp`.
`-sBatch` is the batch per GPU.
On one node, the program runs one Chapel task per GPU:

```bash
./chai_run.sh ./build/bench_models_ddp -sEngine=native -sModel=resnet50 -sNGPUs=4 -sBatch=128
```

Across nodes, the same program runs one process per GPU under `torchrun`, started on every node by `srun`.
The harness builds that command.
`--print-command` prints it without running anything:

```bash
$CHAI_VENV/bin/python benchmarks/harness/run_one.py --experiment demo --repetition 0 --order-index 0 \
  --configuration chai-native-eager --preset resnet50 --program chai --engine native \
  --launcher srun-torchrun --mode eager --nodes 2 --gpus 16 --cores-per-gpu 16 --print-command
```

The Chapel-driven engine runs one locale per node.
`dist_paper/spike/gasnet_launch.sh` starts it through GASNet inside an existing allocation.
`dist_paper/proto/sbatch_proto_2node.sh` is a complete two-node job: a one-GPU smoke run, then the parity test on eight GPUs.
In the harness, this engine is `--engine chapel --launcher chapel-multilocale`.

## Reproducing results

No result files ship with this repository.
The table names the script that runs each experiment and where its output goes.
Paths are relative to `$CHAI_ROOT`.
The `sbatch_*.sh` scripts are Slurm jobs.
The other run scripts expect an allocated node.

| Script | Result | Output |
|---|---|---|
| `benchmarks/run_all.sh` (`MODE=cpu` or `MODE=gpu`) | Operator, MLP and transformer microbenchmarks against PyTorch | logs in `benchmarks/results`; `benchmarks/summarize.py` prints the table |
| `benchmarks/scaling/run_model_size_sweep.sh` | Transformer layer timing across model sizes | logs in `benchmarks/results_model_size`; `summarize_model_size.py` |
| `benchmarks/scaling/sbatch_chai_graphs.sh` | CUDA Graphs on transformer layers | logs in `benchmarks/results_graphs` |
| `benchmarks/scaling/run_param_sweep.sh` | GPT across parameter counts | logs in `benchmarks/results_paramsweep_<arch>`; `summarize_param_sweep.py` |
| `benchmarks/scaling/run_4way.sh` | ChAI eager, ChAI Graphs, PyTorch eager and `torch.compile` on GPT | logs in `benchmarks/results_4way_<arch>`; `summarize_4way.py` |
| `benchmarks/scaling/run_zoo_4way.sh` | The same four setups on all 22 models | logs in `benchmarks/results_zoo4way_<arch>`; `summarize_zoo_4way.py` |
| `benchmarks/scaling/submit_campaign.sh` | Training on CIFAR-10 and enwik8 with checkpoints | logs in `benchmarks/results_campaign/<tag><arch>`; `summarize_campaign.py` |
| `benchmarks/tcparity/run_tcparity.sh` | Training curves of ChAI and PyTorch from shared weights and batches | loss files in `benchmarks/tcparity/results` |
| `benchmarks/parity/run_parity.sh` | Loss parity with plain SGD on the CPU | loss files in `benchmarks/parity/dump_<model>`; `compare.py` judges each pair |
| `benchmarks/scaling/run_fusedadam.sh` | Fused Adam against per-tensor Adam and the PyTorch optimizers | logs in `benchmarks/results_fusedadam_<arch>`; `summarize_fusedadam.py` |
| `benchmarks/scaling/run_fusion_sweep.sh` | Conv-net fusion and channels_last | logs in `benchmarks/results_fusion_<arch>`; `summarize_fusion.py` |
| `test/tiny/fused_ops_parity.cpp` | Fused-kernel parity and timing | standard output |
| `benchmarks/scaling/sbatch_parallel.sh`, `sbatch_parallel_stream.sh` | Several models trained at once in one process | logs in `benchmarks/results_parallel_<arch>` and `benchmarks/results_parallel_stream_<arch>`; `summarize_parallel.py` |
| `benchmarks/scaling/sbatch_profile.sh` | Host-side cost of each part of a training step (zero_grad, forward, loss, backward, optimizer) | logs in `benchmarks/results_profile_<arch>`; `summarize_parallel.py` |
| `benchmarks/scaling/sbatch_long_training.sh` | Sustained training at BERT-base scale | logs in `benchmarks/results_long` |
| `benchmarks/harness/run_matrix.py <matrix>` | DDP throughput of every engine against PyTorch DDP, from a file in `benchmarks/harness/matrices` | writes an sbatch script into `benchmarks/harness/sbatch`; each run appends a row to `benchmarks/harness/results/<experiment>.csv` |
| `benchmarks/harness/summarize.py`, `scaling_table.py` | Median step times, and scaling tables from one-node and two-node CSVs | standard output; `scaling_table.py` writes `benchmarks/harness/results/<name>_scaling.csv` |
| `benchmarks/harness/sbatch_launch_smoke_2node.sh` | Multi-node launch, gradient, loss and engine-average checks before any timed run | `benchmarks/harness/results/launch_smoke_a100_2node_checks.csv`, `_gradient.csv`, `_parity_result_summary.csv`, `_parity_plain_result_summary.csv`, `_average.csv` |
| `dist_paper/proto/sbatch_proto_2node.sh` | Parity of the Chapel-driven engine on two nodes | `dist_paper/proto/results/2node_<job>/smoke.csv` and `parity.csv`; `summarize_proto.py` |

`run_matrix.py` submits nothing.
Every harness row records the source hash, the commit and the LibTorch build.
`sbatch_launch_smoke_2node.sh` needs two exclusive nodes with eight A100 GPUs each.
It also needs a git checkout, because it records the commit and stops if a source file is uncommitted.

## Repository layout

| Path | Contents |
|---|---|
| `lib/` | Chapel modules. `Bridge.chpl` wraps the C bridge. The other `Bridge*.chpl` files define layers, models and the DDP engines. The remaining modules are the original ChAI. |
| `bridge/` | The C bridge: `include/bridge.h`, `lib/bridge.cpp`, the fused CUDA kernels in `lib/fused_ops.cu`, and the DDP code in `lib/dist.cpp` and `lib/dist_native.cpp`. |
| `bridge/third_party/nccl-2.21.5` | `nccl.h` from NCCL 2.21.5, unmodified, with its license. LibTorch links this NCCL version but ships no header for it. Upgrade the two together. |
| `benchmarks/chai` | Chapel benchmark programs. |
| `benchmarks/pytorch` | PyTorch baselines with matching models. |
| `benchmarks/scaling` | Sweeps, job scripts and summarizers. |
| `benchmarks/harness` | The DDP harness: matrices, launchers, checks and CSV tools. |
| `benchmarks/parity`, `benchmarks/tcparity` | Loss and training-curve parity between ChAI and PyTorch. |
| `benchmarks/data` | Dataset preparation scripts. |
| `dist_paper/proto` | The Chapel-driven engine, its checks and its job scripts. |
| `dist_paper/spike` | Environment and launch helpers for multi-locale runs. |
| `dist_paper/parity_diag` | The gradient-average check of the native engine. |
| `test/` | Smoke tests, parity tests and the original ChAI tests. |
| `examples/`, `demos/`, `src/` | The original ChAI examples and demos. |
| `cmake/` | CMake support for Chapel and the LibTorch download. |
| `chai_build.sh`, `chai_run.sh` | Build and run helpers. |

## Credits

ChAI was created by Iain Moncrief ([github.com/Iainmon/ChAI](https://github.com/Iainmon/ChAI)).
It is released under the MIT License in `LICENSE`.
This repository keeps the commit history of the original project.

Mohamed Abdelnaby added:

- the LibTorch bridge and the Chapel modules on top of it;
- fused convolution and transformer kernels, channels_last layouts and CUDA Graphs capture of whole training steps;
- the three DDP engines;
- a collection of 22 models: vision, recurrent and transformer networks;
- the benchmark programs, PyTorch baselines, job scripts and the DDP harness.

These additions were made in the SyNeRGy Lab at Virginia Tech, advised by Wu-chun Feng.

Third-party files keep their own licenses:

- `bridge/include/json.hpp` is [nlohmann/json](https://github.com/nlohmann/json) 3.12.0, under the MIT License.
- `bridge/third_party/nccl-2.21.5/nccl.h` is from NVIDIA NCCL 2.21.5, under the license in `LICENSE.txt` beside it.
