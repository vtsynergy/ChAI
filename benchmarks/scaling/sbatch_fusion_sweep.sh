#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --job-name=fusion_sweep
#SBATCH --output=benchmarks/results_fusion/sweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Fusion and channels_last sweep (run_fusion_sweep.sh) on one GPU, then summarize_fusion.py.
# H200: sbatch -p h200_normal_q --qos=tc_h200_normal_short --gres=gpu:h200:1 --exclude= \
#              --export=ALL,ARCH=h200 benchmarks/scaling/sbatch_fusion_sweep.sh
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
export ARCH="${ARCH:-a100}"
echo "=== node $(hostname) $(date -Iseconds) ARCH=$ARCH ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
bash benchmarks/scaling/run_fusion_sweep.sh
echo; echo "### SUMMARY ###"
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_fusion.py "$ROOT/benchmarks/results_fusion_$ARCH"
