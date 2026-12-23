#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
#
# Multi-model ChAI-vs-PyTorch throughput sweep on one GPU. Submit per arch:
#   A100:  sbatch --partition=a100_normal_q --gres=gpu:a100:1 --job-name=chai_sweep_a100 \
#                 --export=ALL,ARCH=a100 benchmarks/scaling/sbatch_models_sweep.sh
#   H200:  sbatch --partition=h200_normal_q --gres=gpu:h200:1 --job-name=chai_sweep_h200 \
#                 --export=ALL,ARCH=h200 benchmarks/scaling/sbatch_models_sweep.sh
# (The *_preemptable_q partitions are not billed; the sweep is short and can be restarted.)
set -uo pipefail
ROOT=${CHAI_ROOT}
ARCH="${ARCH:-a100}"
export NUM_RUNS="${NUM_RUNS:-3}"
export NUM_ITERS="${NUM_ITERS:-50}"
export WARMUP="${WARMUP:-10}"
echo "==== ChAI models sweep | ARCH=$ARCH | $(date -Iseconds) ===="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
bash "$ROOT/benchmarks/scaling/run_models_sweep.sh"
echo "==== done $(date -Iseconds) ===="
