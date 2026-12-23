#!/usr/bin/env bash
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Model-size sweep on one GPU: the transformer encoder layer at six
# (d_model, n_head, dim_ff) sizes, ChAI vs PyTorch eager vs torch.compile.
# Writes one log per (run, size, variant) to benchmarks/results_model_size;
# summarize_model_size.py builds the table.
# Env: NUM_RUNS (3), THREADS (1), MODE (gpu or cpu), PY_CUDA (Python to use).

set -o pipefail
set -e

cleanup() {
    local code=$?
    pkill -P $$ 2>/dev/null || true
    pkill -KILL -P $$ 2>/dev/null || true
    exit "$code"
}
trap cleanup EXIT TERM INT HUP

BENCH_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
ROOT_DIR="$( cd "$BENCH_DIR/.." && pwd )"
RESULTS_DIR="$BENCH_DIR/results_model_size"
mkdir -p "$RESULTS_DIR"

NUM_RUNS="${NUM_RUNS:-3}"
THREADS="${THREADS:-1}"
MODE="${MODE:-gpu}"
PY_CUDA="${PY_CUDA:-${CHAI_VENV}/bin/python}"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
[[ "$MODE" == "gpu" ]] && module load CUDA/12.6.0 >/dev/null 2>&1 || true
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT_DIR/libtorch/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${LIBRARY_PATH:-}
export CPATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/include:${CPATH:-}
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

CHPL_DEVICE_LIBS=()
PY_DEVICE_ARG=""
if [[ "$MODE" == "gpu" ]]; then
  CHPL_DEVICE_LIBS=(--ldflags "-Wl,--copy-dt-needed-entries" -ltorch_cuda -lc10_cuda)
  PY_DEVICE_ARG="--device cuda"
fi

# Sizes from tiny to about GPT-2-medium width.
# (B, L, d_model, n_head, dim_ff): B and L stay small so the largest size fits in 80 GB
SIZES=(
  "tiny:4:32:64:4:256"
  "small:4:64:128:8:512"
  "base:4:128:256:8:1024"
  "medium:4:128:512:8:2048"
  "large:4:128:768:12:3072"
  "xl:4:128:1024:16:4096"
)

CHPL_FLAGS=(
  --ccflags "-isystem $ROOT_DIR/libtorch/include"
  --ccflags "-isystem $ROOT_DIR/libtorch/include/torch/csrc/api/include"
  --ccflags "-isystem $ROOT_DIR/bridge/include"
  --ccflags "-D_GLIBCXX_USE_CXX11_ABI=1"
  --ldflags "-L$ROOT_DIR/libtorch/lib"
  --ldflags "-L$ROOT_DIR/build"
  --ldflags "-Wl,-rpath,$ROOT_DIR/libtorch/lib"
  "${CHPL_DEVICE_LIBS[@]}"
  -M "$ROOT_DIR/lib"
  --fast
)

echo "=========================================================="
echo " Model-size sweep, MODE=$MODE NUM_RUNS=$NUM_RUNS"
echo " date=$(date -Iseconds)"
[[ "$MODE" == "gpu" ]] && echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "=========================================================="

# Build ChAI bench once
cd "$BENCH_DIR/chai"
chpl "${CHPL_FLAGS[@]}" bench_transformer.chpl -o bench_transformer

rm -f "$RESULTS_DIR"/*.log

for sz in "${SIZES[@]}"; do
  IFS=':' read -r name B L d_model n_head dim_ff <<< "$sz"
  echo
  echo "## SIZE=$name  B=$B L=$L d_model=$d_model n_head=$n_head dim_ff=$dim_ff"
  echo

  for r in $(seq 1 "$NUM_RUNS"); do
    DEVICE_ARG=""
    [[ "$MODE" == "gpu" ]] && DEVICE_ARG="-sDevice=gpu"
    # 5-minute timeout per bench process so a hung run cannot block the sweep.
    # The || echo keeps set -e from stopping the script.
    LOG="$RESULTS_DIR/run${r}_${name}_chai.log"
    echo "[run $r/$NUM_RUNS] chai $name"
    timeout --kill-after=15s 300s \
      "$BENCH_DIR/chai/bench_transformer" \
      $DEVICE_ARG \
      -sBatch=$B -sSeqLen=$L -sDModel=$d_model -sNHead=$n_head -sDimFf=$dim_ff \
      2>&1 | tee "$LOG" || echo "[WARN] chai $name run $r timed out/failed" | tee -a "$LOG"

    LOG="$RESULTS_DIR/run${r}_${name}_pytorch.log"
    echo "[run $r/$NUM_RUNS] pytorch $name"
    timeout --kill-after=15s 300s \
      "$PY_CUDA" "$BENCH_DIR/pytorch/bench_transformer.py" \
      --batch $B --seq $L --d-model $d_model --n-head $n_head --dim-ff $dim_ff \
      --threads $THREADS $PY_DEVICE_ARG \
      2>&1 | tee "$LOG" || echo "[WARN] pytorch $name run $r timed out/failed" | tee -a "$LOG"

    # torch.compile autotune can take longer; allow up to 10 min.
    LOG="$RESULTS_DIR/run${r}_${name}_pytorch_compiled.log"
    echo "[run $r/$NUM_RUNS] pytorch_compiled $name"
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    timeout --kill-after=30s 600s \
      "$PY_CUDA" "$BENCH_DIR/pytorch/bench_transformer_compiled.py" \
      --batch $B --seq $L --d-model $d_model --n-head $n_head --dim-ff $dim_ff \
      --threads $THREADS $PY_DEVICE_ARG --warmup 30 --iters 50 \
      2>&1 | tee "$LOG" || echo "[WARN] pytorch_compiled $name run $r timed out/failed" | tee -a "$LOG"
  done
done

echo
echo "=== Sweep complete; logs in $RESULTS_DIR ==="
