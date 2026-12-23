#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Single-node PyTorch DDP scaling run: torchrun --nproc_per_node=$NGPU
# bench_transformer_ddp.py, NUM_RUNS times. Partition, gres, cpus-per-task, mem and
# output come from the sbatch command line, so one script covers every
# (GPU type, GPU count) pair. Example:
#
#   sbatch --partition=a100_preemptable_q \
#          --gres=gpu:a100:4 --cpus-per-task=32 --mem=256G \
#          --output=${CHAI_ROOT}/benchmarks/results_ddp/a100_4gpu.log \
#          --export=ALL,ARCH=a100,NGPU=4,NUM_RUNS=3 \
#          sbatch_pytorch_ddp.sh
#
# Env: ARCH, NGPU (required), NUM_RUNS (3), BATCH_PER_GPU, SEQ, D_MODEL, N_HEAD,
# DIM_FF, ITERS, WARMUP, SIZE_NAME (log tag).

set -o pipefail
# Exit on error so a failed import or NCCL init does not hold the allocation.
set -e

# On exit or interrupt, kill leftover torchrun and python children so a hung rank
# does not hold the GPU until the wall-time limit.
cleanup() {
    local code=$?
    # Children of this script: TERM first, then KILL.
    pkill -P $$ 2>/dev/null || true
    pkill -KILL -P $$ 2>/dev/null || true
    exit "$code"
}
trap cleanup EXIT TERM INT HUP

BENCH_DIR="${CHAI_ROOT}/benchmarks"
RESULTS_DIR="$BENCH_DIR/results_ddp"
mkdir -p "$RESULTS_DIR"

ARCH="${ARCH:?must set ARCH=a100|h200}"
NGPU="${NGPU:?must set NGPU=1|2|4|8}"
NUM_RUNS="${NUM_RUNS:-3}"

# Per-rank batch; small enough that the 1-GPU run fits in 80 GB on A100.
BATCH_PER_GPU="${BATCH_PER_GPU:-4}"
SEQ="${SEQ:-32}"
D_MODEL="${D_MODEL:-64}"
N_HEAD="${N_HEAD:-4}"
DIM_FF="${DIM_FF:-256}"
ITERS="${ITERS:-100}"
WARMUP="${WARMUP:-10}"

module load GCCcore/13.3.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true

PY="${CHAI_VENV}/bin/python"
TORCHRUN="${CHAI_VENV}/bin/torchrun"

echo "=============================================================="
echo " PyTorch DDP scaling, ARCH=$ARCH NGPU=$NGPU"
echo " B_per_gpu=$BATCH_PER_GPU  total_B=$((BATCH_PER_GPU * NGPU))"
echo " L=$SEQ d_model=$D_MODEL n_head=$N_HEAD dim_ff=$DIM_FF"
echo " host=$(hostname)  date=$(date -Iseconds)"
echo " GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "=============================================================="

# Size tag in the log names, so concurrent (size, ngpu) jobs do not overwrite each
# other's logs: SIZE_NAME if set, else dm<D_MODEL>.
SIZE_TAG="${SIZE_NAME:-dm${D_MODEL}}"

for r in $(seq 1 "$NUM_RUNS"); do
    LOG="$RESULTS_DIR/run${r}_${ARCH}_ddp_${NGPU}gpu_${SIZE_TAG}.log"
    echo
    echo "[run $r/$NUM_RUNS] -> $LOG"
    echo

    # --standalone sets up a single-node rendezvous on a free port. OMP_NUM_THREADS=1
    # keeps each rank single-threaded, as in the ChAI runs. The 10-minute timeout per
    # run bounds a NCCL deadlock or hung rank; the loop then goes on to the next run.
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    timeout --kill-after=30s 600s \
    "$TORCHRUN" --standalone --nproc_per_node="$NGPU" \
        "$BENCH_DIR/pytorch/bench_transformer_ddp.py" \
        --batch-per-gpu "$BATCH_PER_GPU" \
        --seq "$SEQ" --d-model "$D_MODEL" \
        --n-head "$N_HEAD" --dim-ff "$DIM_FF" \
        --iters "$ITERS" --warmup "$WARMUP" \
        --threads 1 2>&1 | tee "$LOG" || {
            rc=$?
            echo "[WARN] run $r exited with $rc (timeout or error); continuing to next run" | tee -a "$LOG"
        }
done

echo
echo "=== DDP $ARCH $NGPU GPUs complete; logs in $RESULTS_DIR ==="
