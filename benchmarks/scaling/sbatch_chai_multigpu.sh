#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Builds bridge_objs, multigpu_smoketest and bench_transformer_dp (multi-GPU,
# thread-local device), then runs:
#   1. multigpu_smoketest: checks that each task stays on its GPU
#   2. bench_transformer_dp: data-parallel transformer training timing
# Env: ARCH, NGPUS (required), NUM_RUNS (3), BATCH, SEQ, D_MODEL, N_HEAD, DIM_FF,
# ITERS, WARMUP.
#
# Resource params on command line:
#   sbatch --partition=a100_preemptable_q \
#          --gres=gpu:a100:2 --cpus-per-task=16 --mem=128G \
#          --output=${CHAI_ROOT}/benchmarks/results_chai_dp/a100_2gpu.log \
#          --export=ALL,ARCH=a100,NGPUS=2,NUM_RUNS=3 \
#          sbatch_chai_multigpu.sh

set -o pipefail
set -e

cleanup() {
    local code=$?
    pkill -P $$ 2>/dev/null || true
    pkill -KILL -P $$ 2>/dev/null || true
    exit "$code"
}
trap cleanup EXIT TERM INT HUP

ROOT_DIR="${CHAI_ROOT}"
BENCH_DIR="$ROOT_DIR/benchmarks"
RESULTS_DIR="$BENCH_DIR/results_chai_dp"
mkdir -p "$RESULTS_DIR"

ARCH="${ARCH:?must set ARCH=a100|h200}"
NGPUS="${NGPUS:?must set NGPUS=...}"
NUM_RUNS="${NUM_RUNS:-3}"

# Model settings (override with --export)
BATCH="${BATCH:-4}"
SEQ="${SEQ:-32}"
D_MODEL="${D_MODEL:-64}"
N_HEAD="${N_HEAD:-4}"
DIM_FF="${DIM_FF:-256}"
ITERS="${ITERS:-100}"
WARMUP="${WARMUP:-10}"

module load GCCcore/13.3.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT_DIR/libtorch/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${LIBRARY_PATH:-}
export CPATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/include:${CPATH:-}
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake

echo "=============================================================="
echo " ChAI multi-GPU bench, ARCH=$ARCH NGPUS=$NGPUS"
echo " host=$(hostname)  date=$(date -Iseconds)"
echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "=============================================================="

# Build bridge_objs
cd "$ROOT_DIR"
echo "[build] CMake build bridge_objs"
timeout --kill-after=30s 600s $CMAKE --build build --target bridge_objs -- -j8 2>&1 | tail -5

# Build the smoke test and the DP benchmark
CHAI_LINK=(
  -L "$ROOT_DIR/libtorch/lib"
  -ltorch_cuda -lc10_cuda
  --ccflags "-I$ROOT_DIR/bridge/include"
  --ldflags "-L$ROOT_DIR/build -Wl,--copy-dt-needed-entries -Wl,-rpath,$ROOT_DIR/libtorch/lib"
)

for src in test/tiny/multigpu_smoketest.chpl benchmarks/chai/bench_transformer_dp.chpl; do
    out="build/$(basename ${src%.chpl})"
    echo "[chpl] $src -> $out"
    timeout --kill-after=15s 300s \
        chpl --fast -M "$ROOT_DIR/lib" \
            "$ROOT_DIR/bridge/include/bridge.h" \
            "${CHAI_LINK[@]}" \
            "$ROOT_DIR/$src" -o "$ROOT_DIR/$out"
done

# Run the smoke test first to check GPU pinning
SMOKE_LOG="$RESULTS_DIR/smoketest_${ARCH}_${NGPUS}gpu.log"
echo
echo "----------------------------------------"
echo "[smoketest] multigpu_smoketest --N=$NGPUS"
echo "----------------------------------------"
timeout --kill-after=30s 300s \
    "$ROOT_DIR/build/multigpu_smoketest" --N=$NGPUS 2>&1 | tee "$SMOKE_LOG"

# Stop if the smoke test failed.
if ! grep -q "PASSED" "$SMOKE_LOG"; then
    echo "[ERROR] Smoketest failed; skipping benchmark"
    exit 2
fi

# Run the DP benchmark NUM_RUNS times
for r in $(seq 1 "$NUM_RUNS"); do
    LOG="$RESULTS_DIR/run${r}_${ARCH}_chai_dp_${NGPUS}gpu_dm${D_MODEL}.log"
    echo
    echo "----------------------------------------"
    echo "[run $r/$NUM_RUNS] bench_transformer_dp NGPUs=$NGPUS"
    echo "----------------------------------------"
    timeout --kill-after=30s 600s \
        "$ROOT_DIR/build/bench_transformer_dp" \
        --NGPUs=$NGPUS \
        --Batch=$BATCH --SeqLen=$SEQ \
        --DModel=$D_MODEL --NHead=$N_HEAD --DimFf=$DIM_FF \
        --NumIters=$ITERS --WarmupIters=$WARMUP \
        2>&1 | tee "$LOG" || echo "[WARN] run $r failed/timed-out" | tee -a "$LOG"
done

echo
echo "=== ChAI multi-GPU bench complete ==="
