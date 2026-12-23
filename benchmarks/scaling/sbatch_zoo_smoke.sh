#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=zoo_smoke
#SBATCH --output=benchmarks/zoo_smoke_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Builds and runs the model zoo smoke test (test/tiny/models_smoketest.chpl) on one
# A100, without a bridge rebuild.
set -uo pipefail
cd ${CHAI_ROOT}
echo "=== node $(hostname)  $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

echo; echo "### BUILD zoo smoke (no bridge rebuild, Chapel only) ###"
${CHAI_ROOT}/chai_build.sh test/tiny/models_smoketest.chpl models_smoketest --no-bridge || { echo BUILD_ZOO_FAIL; exit 2; }

echo; echo "### RUN zoo smoke ###"
${CHAI_ROOT}/chai_run.sh ./build/models_smoketest -sDevice=gpu || { echo ZOO_SMOKE_FAIL; exit 3; }
echo; echo "=== DONE $(date) ==="
