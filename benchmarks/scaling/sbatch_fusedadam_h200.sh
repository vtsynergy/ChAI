#!/bin/bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=fa_h200
#SBATCH --output=benchmarks/fa_h200_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Fused-Adam sweep (run_fusedadam.sh, 3 runs) on one H200, then summarize_fusedadam.py.
set -uo pipefail
cd ${CHAI_ROOT}
echo "=== node $(hostname)  $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
# Reuses the bench binary built on A100; it runs on any GPU type.
export ARCH=h200 NRUN=3 ITERS=30 WARM=20
bash benchmarks/scaling/run_fusedadam.sh
echo "=== summarize ==="
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_fusedadam.py \
  benchmarks/results_fusedadam_h200 --num-runs 3
echo "=== DONE $(date) ==="
