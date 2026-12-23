#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=fa_sweep
#SBATCH --output=benchmarks/fa_sweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Fused-Adam sweep (run_fusedadam.sh, 3 runs) on one A100, then summarize_fusedadam.py.
set -uo pipefail
cd ${CHAI_ROOT}
export ARCH=a100 NRUN=3 ITERS=30 WARM=20
bash benchmarks/scaling/run_fusedadam.sh
echo "=== summarize ==="
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_fusedadam.py \
  benchmarks/results_fusedadam_a100 --num-runs 3
echo "=== DONE $(date) ==="
