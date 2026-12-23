#!/usr/bin/env bash
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:45:00
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Multi-node PyTorch DDP: one torchrun per node, each starting NGPU_PER_NODE ranks.
# The rendezvous uses the first node's hostname on MASTER_PORT. Pass the placement
# options on the sbatch command line:
#
#   sbatch --partition=a100_normal_q --qos=tc_a100_normal_base \
#          --nodes=2 --gres=gpu:a100:8 --cpus-per-task=64 --mem=512G \
#          --output=${CHAI_ROOT}/benchmarks/results_ddp/a100_16gpu.log \
#          --export=ALL,ARCH=a100,NGPU_PER_NODE=8 \
#          sbatch_pytorch_ddp_multinode.sh
#
# Total GPUs = SLURM_NNODES * NGPU_PER_NODE. Env: ARCH, NGPU_PER_NODE (required),
# NUM_RUNS and the model sizes as in sbatch_pytorch_ddp.sh.

set -o pipefail
set -e

# Multi-node DDP can deadlock at NCCL init if the rendezvous is misconfigured, and
# srun then does not return. The trap kills leftover children on exit or interrupt.
cleanup() {
    local code=$?
    pkill -P $$ 2>/dev/null || true
    pkill -KILL -P $$ 2>/dev/null || true
    exit "$code"
}
trap cleanup EXIT TERM INT HUP

BENCH_DIR="${CHAI_ROOT}/benchmarks"
RESULTS_DIR="$BENCH_DIR/results_ddp"
mkdir -p "$RESULTS_DIR"

ARCH="${ARCH:?must set ARCH=a100|h200}"
NGPU_PER_NODE="${NGPU_PER_NODE:?must set NGPU_PER_NODE=...}"
NUM_RUNS="${NUM_RUNS:-3}"

BATCH_PER_GPU="${BATCH_PER_GPU:-4}"
SEQ="${SEQ:-32}"
D_MODEL="${D_MODEL:-64}"
N_HEAD="${N_HEAD:-4}"
DIM_FF="${DIM_FF:-256}"
ITERS="${ITERS:-100}"
WARMUP="${WARMUP:-10}"

module load GCCcore/13.3.0 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true

TORCHRUN="${CHAI_VENV}/bin/torchrun"

# From Slurm
NNODES="${SLURM_NNODES:-1}"
TOTAL_GPUS=$((NNODES * NGPU_PER_NODE))
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASTER_PORT=$((20000 + RANDOM % 10000))

echo "=============================================================="
echo " PyTorch DDP multi-node, ARCH=$ARCH NNODES=$NNODES NGPU_PER_NODE=$NGPU_PER_NODE"
echo " TOTAL_GPUS=$TOTAL_GPUS  total_B=$((BATCH_PER_GPU * TOTAL_GPUS))"
echo " master=$MASTER_ADDR:$MASTER_PORT  nodelist=$SLURM_JOB_NODELIST"
echo " date=$(date -Iseconds)"
echo "=============================================================="

SIZE_TAG="${SIZE_NAME:-dm${D_MODEL}}"

for r in $(seq 1 "$NUM_RUNS"); do
    LOG="$RESULTS_DIR/run${r}_${ARCH}_ddp_${TOTAL_GPUS}gpu_${NNODES}node_${SIZE_TAG}.log"
    echo
    echo "[run $r/$NUM_RUNS] -> $LOG"

    # srun starts one torchrun per node, and each torchrun starts NGPU_PER_NODE
    # processes. node_rank is $SLURM_PROCID, the node index when ntasks-per-node=1.
    # timeout caps each run at 15 minutes (multi-node start-up is slower), then
    # kills the srun and torchrun tree so the next run can start.
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    timeout --kill-after=60s 900s \
    srun --output="$LOG" --error="$LOG" \
        bash -c "
            $TORCHRUN \
                --nnodes=$NNODES \
                --nproc_per_node=$NGPU_PER_NODE \
                --node_rank=\$SLURM_PROCID \
                --master_addr=$MASTER_ADDR \
                --master_port=$MASTER_PORT \
                $BENCH_DIR/pytorch/bench_transformer_ddp.py \
                    --batch-per-gpu $BATCH_PER_GPU \
                    --seq $SEQ --d-model $D_MODEL \
                    --n-head $N_HEAD --dim-ff $DIM_FF \
                    --iters $ITERS --warmup $WARMUP \
                    --threads 1
        " || {
            rc=$?
            echo "[WARN] multi-node run $r exited with $rc (timeout/error); continuing" | tee -a "$LOG"
        }
done

echo
echo "=== Multi-node DDP $ARCH $TOTAL_GPUS GPUs complete ==="
