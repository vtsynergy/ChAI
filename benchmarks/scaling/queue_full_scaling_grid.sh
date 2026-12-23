#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Queues the PyTorch DDP scaling grid (model size x GPU count x GPU type) on the
# tc_{a100,h200}_normal_short QOS. Short wall times (15 min on one node, 30 min
# multi-node) let Slurm backfill the jobs.
#   GPU types:   A100, H200
#   GPU counts:  1, 2, 4, 8 (one node), 16 (2 nodes), 32 (4 nodes, A100 only)
#   Model sizes: tiny (d_model=64), base (d_model=256), xl (d_model=1024)
# Usage: bash queue_full_scaling_grid.sh

set -euo pipefail

BENCH_DIR="${CHAI_ROOT}/benchmarks"
SCRIPT_SINGLE="$BENCH_DIR/scaling/sbatch_pytorch_ddp.sh"
SCRIPT_MULTI="$BENCH_DIR/scaling/sbatch_pytorch_ddp_multinode.sh"
RESULTS_DIR="$BENCH_DIR/results_scaling_grid"
mkdir -p "$RESULTS_DIR"

# (size_name, batch_per_gpu, seq, d_model, n_head, dim_ff)
SIZES=(
    "tiny:4:32:64:4:256"
    "base:4:128:256:8:1024"
    "xl:4:128:1024:16:4096"
)

submit_single() {
    local arch="$1" ngpu="$2" cpus="$3" mem="$4" sz_spec="$5"
    IFS=':' read -r name bpg seq dm nh df <<< "$sz_spec"
    local part="${arch}_normal_q"
    local qos="tc_${arch}_normal_short"
    local out="$RESULTS_DIR/sbatch_${arch}_${ngpu}gpu_${name}.out"
    sbatch \
        --partition="$part" --qos="$qos" \
        --gres=gpu:${arch}:${ngpu} \
        --cpus-per-task=${cpus} \
        --mem=${mem} \
        --time=00:15:00 \
        --output="$out" \
        --job-name="ddp_${arch}_${ngpu}_${name}" \
        --export=ALL,ARCH=$arch,NGPU=$ngpu,NUM_RUNS=3,BATCH_PER_GPU=$bpg,SEQ=$seq,D_MODEL=$dm,N_HEAD=$nh,DIM_FF=$df,ITERS=100,WARMUP=10 \
        "$SCRIPT_SINGLE"
}

submit_multi() {
    local arch="$1" nnodes="$2" cpus="$3" mem="$4" sz_spec="$5"
    IFS=':' read -r name bpg seq dm nh df <<< "$sz_spec"
    local part="${arch}_normal_q"
    local qos="tc_${arch}_normal_short"
    local tg=$((nnodes * 8))
    local out="$RESULTS_DIR/sbatch_${arch}_${tg}gpu_${nnodes}node_${name}.out"
    sbatch \
        --partition="$part" --qos="$qos" \
        --nodes=$nnodes --ntasks-per-node=1 \
        --gres=gpu:${arch}:8 \
        --cpus-per-task=${cpus} \
        --mem=${mem} \
        --time=00:30:00 \
        --output="$out" \
        --job-name="ddp_${arch}_${tg}_${name}_mn" \
        --export=ALL,ARCH=$arch,NGPU_PER_NODE=8,NUM_RUNS=3,BATCH_PER_GPU=$bpg,SEQ=$seq,D_MODEL=$dm,N_HEAD=$nh,DIM_FF=$df,ITERS=100,WARMUP=10 \
        "$SCRIPT_MULTI"
}

echo "============================================================"
echo " Full scaling grid, _short QOS, tight backfill --time"
echo " Architectures: A100 + H200"
echo " Model sizes:   ${SIZES[*]}"
echo " GPU counts:    1, 2, 4, 8 (single) + 16 (multi) + 32 (multi, A100)"
echo " date=$(date -Iseconds)"
echo "============================================================"

for sz in "${SIZES[@]}"; do
    name="${sz%%:*}"
    echo
    echo "=== Size: $name ==="

    # A100, one node: 1, 2, 4, 8 GPUs
    submit_single a100 1 8   64G  "$sz"
    submit_single a100 2 16  128G "$sz"
    submit_single a100 4 32  256G "$sz"
    submit_single a100 8 56  512G "$sz"   # 56 CPUs is the CPU cap of the _short QOS

    # A100, 2 and 4 nodes: 16 and 32 GPUs
    submit_multi  a100 2 32  256G "$sz"   # 16 GPU
    submit_multi  a100 4 32  256G "$sz"   # 32 GPU

    # H200, one node: 1, 2, 4, 8 GPUs
    submit_single h200 1 4   64G  "$sz"
    submit_single h200 2 8   128G "$sz"
    submit_single h200 4 16  256G "$sz"
    submit_single h200 8 32  512G "$sz"

    # H200, 2 nodes: 16 GPUs
    submit_multi  h200 2 32  256G "$sz"   # 16 GPU
done

echo
echo "============================================================"
echo " Queue submitted. Watch with:"
echo "   squeue -u \$USER -o '%i %T %P %j %M %L %D %b %R'"
echo "============================================================"
