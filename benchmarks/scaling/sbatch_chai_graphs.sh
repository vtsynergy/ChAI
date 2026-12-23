#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Builds bench_transformer_graphs and runs it at the six model sizes of
# run_model_size_sweep.sh, in fwd and step capture modes, NUM_RUNS times each.
# Logs go to benchmarks/results_graphs. Env: ARCH (required), NUM_RUNS (3).
#
# Usage:
#   sbatch --partition=a100_normal_q --qos=tc_a100_normal_short \
#          --gres=gpu:a100:1 --cpus-per-task=8 --mem=64G \
#          --output=${CHAI_ROOT}/benchmarks/results_graphs/a100.log \
#          --export=ALL,ARCH=a100,NUM_RUNS=3 \
#          sbatch_chai_graphs.sh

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
RESULTS_DIR="$BENCH_DIR/results_graphs"
mkdir -p "$RESULTS_DIR"

ARCH="${ARCH:?must set ARCH=a100|h200}"
NUM_RUNS="${NUM_RUNS:-3}"

module load GCCcore/13.3.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT_DIR/libtorch/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${LIBRARY_PATH:-}
export CPATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/include:${CPATH:-}
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake

echo "============================================================"
echo " ChAI CUDA Graphs bench, ARCH=$ARCH NUM_RUNS=$NUM_RUNS"
echo " host=$(hostname)  date=$(date -Iseconds)"
echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "============================================================"

# Rebuild bridge_objs.
cd "$ROOT_DIR"
timeout --kill-after=30s 600s $CMAKE --build build --target bridge_objs -- -j8 2>&1 | tail -3

# Build the graphs benchmark with the usual ChAI link flags.
CHAI_LINK=(
  -L "$ROOT_DIR/libtorch/lib"
  -ltorch_cuda -lc10_cuda
  --ccflags "-I$ROOT_DIR/bridge/include"
  --ldflags "-L$ROOT_DIR/build -Wl,--copy-dt-needed-entries -Wl,-rpath,$ROOT_DIR/libtorch/lib"
)
echo "[chpl] bench_transformer_graphs"
timeout --kill-after=15s 300s \
    chpl --fast -M "$ROOT_DIR/lib" \
        "$ROOT_DIR/bridge/include/bridge.h" \
        "${CHAI_LINK[@]}" \
        "$ROOT_DIR/benchmarks/chai/bench_transformer_graphs.chpl" \
        -o "$ROOT_DIR/build/bench_transformer_graphs"

# Same sizes as run_model_size_sweep.sh
SIZES=(
  "tiny:4:32:64:4:256"
  "small:4:64:128:8:512"
  "base:4:128:256:8:1024"
  "medium:4:128:512:8:2048"
  "large:4:128:768:12:3072"
  "xl:4:128:1024:16:4096"
)

for sz in "${SIZES[@]}"; do
    IFS=':' read -r name B L dm nh df <<< "$sz"
    echo
    echo "## SIZE=$name (B=$B L=$L d_model=$dm n_head=$nh dim_ff=$df) ##"
    for mode in fwd step; do
        for r in $(seq 1 "$NUM_RUNS"); do
            LOG="$RESULTS_DIR/run${r}_${ARCH}_${name}_graphs_${mode}.log"
            echo "[run $r/$NUM_RUNS] $name mode=$mode"
            timeout --kill-after=30s 300s \
                "$ROOT_DIR/build/bench_transformer_graphs" \
                -sBatch=$B -sSeqLen=$L \
                -sDModel=$dm -sNHead=$nh -sDimFf=$df \
                -sNumIters=100 -sWarmupIters=20 \
                -sCaptureMode=$mode \
                2>&1 | tee "$LOG" || \
                echo "[WARN] $name mode=$mode run $r failed" | tee -a "$LOG"
        done
    done
done

echo
echo "=== ChAI CUDA Graphs bench complete; logs in $RESULTS_DIR ==="
