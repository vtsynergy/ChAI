#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Sustained training at BERT-base scale for a fixed wall-time budget, one
# (variant, arch) pair per job. Variants:
#   chai_eager  | chai_graphs  | pt_eager  | pt_compile
# Env: ARCH, VARIANT (required), MAX_SECONDS (10800), NUM_LAYERS, BATCH, SEQ,
# D_MODEL, N_HEAD, DIM_FF, WARMUP, LOG_EVERY, LR.
#
# Submit with:
#   sbatch --partition=a100_normal_q --qos=tc_a100_normal_short \
#          --gres=gpu:a100:1 --cpus-per-task=8 --mem=128G \
#          --output=${CHAI_ROOT}/benchmarks/results_long/a100_chai_eager.log \
#          --export=ALL,ARCH=a100,VARIANT=chai_eager,MAX_SECONDS=10800 \
#          sbatch_long_training.sh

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
RESULTS_DIR="$BENCH_DIR/results_long"
mkdir -p "$RESULTS_DIR"

ARCH="${ARCH:?must set ARCH=a100|h200}"
VARIANT="${VARIANT:?must set VARIANT=chai_eager|chai_graphs|pt_eager|pt_compile}"
MAX_SECONDS="${MAX_SECONDS:-10800}"

# Model scale: BERT-base by default.
NUM_LAYERS="${NUM_LAYERS:-12}"
BATCH="${BATCH:-16}"
SEQ="${SEQ:-128}"
D_MODEL="${D_MODEL:-768}"
N_HEAD="${N_HEAD:-12}"
DIM_FF="${DIM_FF:-3072}"
WARMUP="${WARMUP:-50}"
LOG_EVERY="${LOG_EVERY:-500}"
LR="${LR:-1e-4}"

module load GCCcore/13.3.0 2>/dev/null || true
module load CUDA/12.6.0   2>/dev/null || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT_DIR/libtorch/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${LIBRARY_PATH:-}
export CPATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/include:${CPATH:-}
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake
PY_CUDA="${CHAI_VENV}/bin/python"

LOG="$RESULTS_DIR/${ARCH}_${VARIANT}.log"

echo "============================================================" | tee "$LOG"
echo " Long-training bench  ARCH=$ARCH  VARIANT=$VARIANT" | tee -a "$LOG"
echo " Model: ${NUM_LAYERS}L  d_model=${D_MODEL}  n_head=${N_HEAD}  dim_ff=${DIM_FF}" | tee -a "$LOG"
echo " Workload: B=${BATCH}  L=${SEQ}" | tee -a "$LOG"
echo " Budget: ${MAX_SECONDS} s" | tee -a "$LOG"
echo " host=$(hostname)  date=$(date -Iseconds)" | tee -a "$LOG"
echo " GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

case "$VARIANT" in
    chai_eager|chai_graphs)
        # Build bridge_objs in case the bridge sources changed.
        cd "$ROOT_DIR"
        $CMAKE --build build --target bridge_objs -- -j8 2>&1 | tail -3 | tee -a "$LOG"

        CHAI_LINK=(
          -L "$ROOT_DIR/libtorch/lib"
          -ltorch_cuda -lc10_cuda
          --ccflags "-I$ROOT_DIR/bridge/include"
          --ldflags "-L$ROOT_DIR/build -Wl,--copy-dt-needed-entries -Wl,-rpath,$ROOT_DIR/libtorch/lib"
        )
        echo "[chpl] bench_long_training" | tee -a "$LOG"
        chpl --fast -M "$ROOT_DIR/lib" \
            "$ROOT_DIR/bridge/include/bridge.h" \
            "${CHAI_LINK[@]}" \
            "$BENCH_DIR/chai/bench_long_training.chpl" \
            -o "$ROOT_DIR/build/bench_long_training" 2>&1 | tee -a "$LOG"

        USE_GRAPHS_FLAG="false"
        [ "$VARIANT" = "chai_graphs" ] && USE_GRAPHS_FLAG="true"

        "$ROOT_DIR/build/bench_long_training" \
            -sNumLayers=$NUM_LAYERS \
            -sBatch=$BATCH -sSeqLen=$SEQ \
            -sDModel=$D_MODEL -sNHead=$N_HEAD -sDimFf=$DIM_FF \
            -sMaxSeconds=$MAX_SECONDS -sWarmupSteps=$WARMUP -sLogEvery=$LOG_EVERY \
            -sLR=$LR \
            -sUseGraphs=$USE_GRAPHS_FLAG \
            2>&1 | tee -a "$LOG"
        ;;

    pt_eager|pt_compile)
        COMPILE_FLAG=""
        [ "$VARIANT" = "pt_compile" ] && COMPILE_FLAG="--compile"

        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$PY_CUDA" "$BENCH_DIR/pytorch/bench_long_training.py" \
            --num-layers $NUM_LAYERS \
            --batch $BATCH --seq $SEQ \
            --d-model $D_MODEL --n-head $N_HEAD --dim-ff $DIM_FF \
            --max-seconds $MAX_SECONDS --warmup-steps $WARMUP \
            --log-every $LOG_EVERY --lr $LR \
            --device cuda --threads 1 \
            $COMPILE_FLAG \
            2>&1 | tee -a "$LOG"
        ;;

    *)
        echo "Unknown VARIANT=$VARIANT" | tee -a "$LOG"
        exit 2
        ;;
esac

echo "=== ${ARCH}_${VARIANT} complete ===" | tee -a "$LOG"
