#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Queues sbatch_pytorch_ddp.sh for three model sizes on A100 and H200 at 1 to 8 GPUs,
# to find the model size at which DDP all-reduce overhead stops dominating.
# Usage: bash queue_size_scaling.sh

BENCH_DIR="${CHAI_ROOT}/benchmarks"
SCRIPT="$BENCH_DIR/scaling/sbatch_pytorch_ddp.sh"
RESULTS_DIR="$BENCH_DIR/results_ddp_size"
mkdir -p "$RESULTS_DIR"

# (size_name, B_per_gpu, seq, d_model, n_head, dim_ff)
SIZES=(
    "tiny:4:32:64:4:256"
    "base:4:128:256:8:1024"
    "large:4:128:768:12:3072"
)

submit_single() {
    local arch="$1" ngpu="$2" cpus="$3" mem="$4" part="$5" sz="$6"
    IFS=':' read -r name bpg seq dm nh df <<< "$sz"
    local out="$RESULTS_DIR/sbatch_${arch}_${ngpu}gpu_${name}.out"
    sbatch \
        --partition="$part" \
        --gres=gpu:${arch}:${ngpu} \
        --cpus-per-task=${cpus} \
        --mem=${mem} \
        --output="$out" \
        --job-name="ddp_${arch}_${ngpu}_${name}" \
        --export=ALL,ARCH=$arch,NGPU=$ngpu,NUM_RUNS=3,BATCH_PER_GPU=$bpg,SEQ=$seq,D_MODEL=$dm,N_HEAD=$nh,DIM_FF=$df \
        "$SCRIPT"
}

echo "=== Queueing 2D scaling: gpu_count x model_size ==="
echo ""

# Per size: small GPU counts on the preemptable partitions (not billed), the rest on normal_q
for sz in "${SIZES[@]}"; do
    name="${sz%%:*}"
    echo "Size: $name"

    # A100 preemptable: 1, 2, 4 GPUs
    submit_single a100 1 8   64G  a100_preemptable_q "$sz"
    submit_single a100 2 16  128G a100_preemptable_q "$sz"
    submit_single a100 4 32  256G a100_preemptable_q "$sz"
    # A100 normal_q: 8 GPUs (preemptable cap is 4)
    submit_single a100 8 64  512G a100_normal_q "$sz"

    # H200 preemptable: 1, 2 GPUs (cap is 2)
    submit_single h200 1 4   64G  h200_preemptable_q "$sz"
    submit_single h200 2 8   128G h200_preemptable_q "$sz"
    # H200 normal_q: 4, 8 GPUs
    submit_single h200 4 16  256G h200_normal_q "$sz"
    submit_single h200 8 32  512G h200_normal_q "$sz"
done

echo
echo "=== All size x scaling jobs queued ==="
