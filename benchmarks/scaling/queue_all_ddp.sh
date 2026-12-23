#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Queues sbatch_pytorch_ddp.sh on A100 and H200 at 1, 2, 4 and 8 GPUs (3 runs each).
# All jobs go to the *_preemptable_q partitions, which are not billed; they run
# whenever the QOS GPU quota allows.
#
# Usage:  bash queue_all_ddp.sh
# Check:  squeue -u $USER -o "%i %T %P %R %D %b %S"

BENCH_DIR="${CHAI_ROOT}/benchmarks"
SCRIPT="$BENCH_DIR/scaling/sbatch_pytorch_ddp.sh"
RESULTS_DIR="$BENCH_DIR/results_ddp"
mkdir -p "$RESULTS_DIR"

submit() {
    local arch="$1" ngpu="$2" cpus="$3" mem="$4" part="$5"
    local out="$RESULTS_DIR/sbatch_${arch}_${ngpu}gpu.out"
    sbatch \
        --partition="$part" \
        --gres=gpu:${arch}:${ngpu} \
        --cpus-per-task=${cpus} \
        --mem=${mem} \
        --output="$out" \
        --job-name="ddp_${arch}_${ngpu}" \
        --export=ALL,ARCH=$arch,NGPU=$ngpu,NUM_RUNS=3 \
        "$SCRIPT"
}

echo "=== Queueing A100 DDP jobs ==="
submit a100 1 8   64G  a100_preemptable_q
submit a100 2 16  128G a100_preemptable_q
submit a100 4 32  256G a100_preemptable_q
submit a100 8 64  512G a100_preemptable_q

echo
echo "=== Queueing H200 DDP jobs ==="
# H200 nodes have 64 CPUs. CPUs stay proportional to the GPU count, within the
# node maximum.
submit h200 1 4   64G  h200_preemptable_q
submit h200 2 8   128G h200_preemptable_q
submit h200 4 16  256G h200_preemptable_q
submit h200 8 32  512G h200_preemptable_q

echo
echo "=== All jobs queued; check with: squeue -u $USER ==="
