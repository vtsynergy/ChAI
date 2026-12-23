#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=fa_all
#SBATCH --output=benchmarks/fa_all_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Builds the fused-Adam smoke test (with a bridge rebuild) and bench_models, checks
# that per-tensor and fused Adam agree, then runs the fused-Adam sweep and summary
# on one A100.
set -uo pipefail
cd ${CHAI_ROOT}
echo "=== node $(hostname)  $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

echo; echo "### BUILD smoke (with bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh test/tiny/fusedadam_smoketest.chpl fusedadam_smoketest || { echo BUILD_SMOKE_FAIL; exit 2; }
echo; echo "### BUILD bench (no bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_BENCH_FAIL; exit 3; }

echo; echo "### RUN equivalence smoke (per-tensor vs fused, identical init) ###"
if ${CHAI_ROOT}/chai_run.sh ./build/fusedadam_smoketest -sDevice=gpu; then
  echo "SMOKE_PASS"
else
  echo "SMOKE_FAIL: not running sweep"; exit 4
fi

echo; echo "### FULL SWEEP (8 configs x 5 variants x 3 runs) ###"
export ARCH=a100 NRUN=3 ITERS=30 WARM=20
bash benchmarks/scaling/run_fusedadam.sh

echo; echo "### SUMMARY ###"
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_fusedadam.py \
  benchmarks/results_fusedadam_a100 --num-runs 3

echo; echo "=== ALL DONE $(date) ==="
