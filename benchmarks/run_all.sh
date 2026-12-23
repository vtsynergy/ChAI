#!/usr/bin/env bash
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# ChAI vs PyTorch benchmark runner (CPU or GPU). Runs each benchmark NUM_RUNS
# times (default 5), saves per-run logs and aggregates them with summarize.py.
# Variants:
#   * ChAI (Chapel + direct Bridge calls into libtorch)
#   * PyTorch nn.Module
#   * PyTorch without nn.Module (F.* over raw tensors)
#   * PyTorch torch.compile (Inductor-compiled nn.Module)
# Run on a compute node (salloc), not on a login node.
#
# Modes:
#   MODE=cpu  (default): single-thread CPU baseline
#   MODE=gpu:            A100 GPU, FP32, all benchmarks use cuda; needs the
#                         CUDA libtorch zip extracted into ./libtorch_cuda/ and
#                         a Python venv with torch-cu126 at $PY_CUDA.
#
# No `set -e`: one failing benchmark does not stop the suite. Failures are
# logged, and summarize.py skips missing log files.
set -o pipefail

BENCH_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ROOT_DIR="$( cd "$BENCH_DIR/.." && pwd )"
RESULTS_DIR="$BENCH_DIR/results"
mkdir -p "$RESULTS_DIR"

NUM_RUNS="${NUM_RUNS:-5}"
THREADS="${THREADS:-1}"
MODE="${MODE:-cpu}"

# Python interpreters
PY_DEFAULT="${PY_DEFAULT:-python3}"
PY_COMPILE="${PY_COMPILE:-$HOME/.venvs/torch-compile-bench/bin/python}"
PY_CUDA="${PY_CUDA:-${CHAI_VENV}/bin/python}"

# Environment
module load GCCcore/13.3.0 >/dev/null 2>&1 || true
export CHPL_COMM=none
export CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT_DIR/libtorch/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${LIBRARY_PATH:-}
export CPATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/include:${CPATH:-}
export OMP_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
export CHPL_RT_NUM_THREADS_PER_LOCALE=$THREADS

# Per-mode setup
CHAI_DEVICE_ARG=""
PY_DEVICE_ARG=""
PY_TO_USE="$PY_DEFAULT"
PY_COMPILE_TO_USE="$PY_COMPILE"
EXTRA_CHPL_LD=()

if [[ "$MODE" == "gpu" ]]; then
  module load CUDA/12.6.0 >/dev/null 2>&1 || true
  # Indirect libcudart DT_NEEDED resolution, required when linking
  # against libtorch_cuda.so / libc10_cuda.so without their explicit -l flags.
  EXTRA_CHPL_LD=(
    --ldflags "-Wl,--copy-dt-needed-entries"
    -ltorch_cuda
    -lc10_cuda
  )
  CHAI_DEVICE_ARG="-sDevice=gpu"
  PY_DEVICE_ARG="--device cuda"
  if [[ -x "$PY_CUDA" ]]; then
    PY_TO_USE="$PY_CUDA"
    PY_COMPILE_TO_USE="$PY_CUDA"   # torch 2.6+cu126 supports Dynamo on Py3.11
  else
    echo "Warning: $PY_CUDA not found; falling back to $PY_DEFAULT (likely lacks CUDA wheels)"
  fi
elif [[ -x "$PY_COMPILE" ]]; then
  : # CPU mode: PY_COMPILE for the compiled benchmark (Py3.11 + CPU torch)
else
  echo "Warning: $PY_COMPILE not found; compiled benchmark will fall back to PY_DEFAULT"
  PY_COMPILE_TO_USE="$PY_DEFAULT"
fi

CHPL_FLAGS=(
  --ccflags "-isystem $ROOT_DIR/libtorch/include"
  --ccflags "-isystem $ROOT_DIR/libtorch/include/torch/csrc/api/include"
  --ccflags "-isystem $ROOT_DIR/bridge/include"
  --ccflags "-D_GLIBCXX_USE_CXX11_ABI=1"
  --ldflags "-L$ROOT_DIR/libtorch/lib"
  --ldflags "-L$ROOT_DIR/build"
  --ldflags "-Wl,-rpath,$ROOT_DIR/libtorch/lib"
  "${EXTRA_CHPL_LD[@]}"
  -M "$ROOT_DIR/lib"
  --fast
)

echo "============================================================"
echo " ChAI vs PyTorch, MODE=$MODE NUM_RUNS=$NUM_RUNS THREADS=$THREADS"
echo " date=$(date -Iseconds)"
if [[ "$MODE" == "gpu" ]]; then
  echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
fi
echo "============================================================"

# Build Chapel binaries once
cd "$BENCH_DIR/chai"
for src in bench_microops.chpl bench_mlp.chpl bench_transformer.chpl; do
  out="${src%.chpl}"
  echo "[chpl] building $src -> $out"
  chpl "${CHPL_FLAGS[@]}" "$src" -o "$out"
done

# Clean old per-run logs
rm -f "$RESULTS_DIR"/run*.log

run_one() {
  local label="$1"   # e.g. "chai_microops"
  local cmd="$2"     # full command line
  local run_idx="$3"
  local log="$RESULTS_DIR/run${run_idx}_${label}.log"
  echo
  echo "----------------------------------------"
  echo "[run $run_idx] $label"
  echo "----------------------------------------"
  (bash -c "$cmd" 2>&1; echo "[exit=$?]") | tee "$log" || true
}

for r in $(seq 1 "$NUM_RUNS"); do
  echo
  echo "############################################################"
  echo "## RUN $r / $NUM_RUNS"
  echo "############################################################"

  # ChAI
  run_one "chai_microops"    "$BENCH_DIR/chai/bench_microops $CHAI_DEVICE_ARG"     "$r"
  run_one "chai_mlp"         "$BENCH_DIR/chai/bench_mlp $CHAI_DEVICE_ARG"          "$r"
  run_one "chai_transformer" "$BENCH_DIR/chai/bench_transformer $CHAI_DEVICE_ARG"  "$r"

  # PyTorch nn.Module
  run_one "pytorch_microops"    "$PY_TO_USE $BENCH_DIR/pytorch/bench_microops.py --threads $THREADS $PY_DEVICE_ARG"    "$r"
  run_one "pytorch_mlp"         "$PY_TO_USE $BENCH_DIR/pytorch/bench_mlp.py --threads $THREADS $PY_DEVICE_ARG"         "$r"
  run_one "pytorch_transformer" "$PY_TO_USE $BENCH_DIR/pytorch/bench_transformer.py --threads $THREADS $PY_DEVICE_ARG" "$r"

  # PyTorch bare libtorch (no nn.Module)
  run_one "pytorch_raw_mlp"         "$PY_TO_USE $BENCH_DIR/pytorch/bench_mlp_raw.py --threads $THREADS $PY_DEVICE_ARG"         "$r"
  run_one "pytorch_raw_transformer" "$PY_TO_USE $BENCH_DIR/pytorch/bench_transformer_raw.py --threads $THREADS $PY_DEVICE_ARG" "$r"

  # PyTorch torch.compile
  # CPU mode: run the dedicated Python 3.11 venv with LD_LIBRARY_PATH cleared, so
  # it uses its own CPU libtorch and not ChAI's (the two would clash).
  # GPU mode: $PY_CUDA has torch 2.6+cu126, and LD_LIBRARY_PATH stays on
  # libtorch_cuda, which matches the venv's CUDA build.
  if [[ "$MODE" == "gpu" ]]; then
    run_one "pytorch_compiled_transformer" \
            "OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
             $PY_COMPILE_TO_USE $BENCH_DIR/pytorch/bench_transformer_compiled.py --threads $THREADS $PY_DEVICE_ARG" \
            "$r"
  else
    run_one "pytorch_compiled_transformer" \
            "env -u LD_LIBRARY_PATH -u LIBRARY_PATH -u CPATH \
             OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
             $PY_COMPILE_TO_USE $BENCH_DIR/pytorch/bench_transformer_compiled.py --threads $THREADS" \
            "$r"
  fi
done

# Aggregate across runs
python3 "$BENCH_DIR/summarize.py" "$RESULTS_DIR" --num-runs "$NUM_RUNS" | tee "$RESULTS_DIR/summary.txt"

echo
echo "=== All benchmarks complete (MODE=$MODE). See $RESULTS_DIR/summary.txt ==="
