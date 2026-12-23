#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=zoo2
#SBATCH --output=benchmarks/zoo2_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Builds the zoo smoke test (13 vision models) and bench_models, runs the smoke test,
# then compares ChAI and PyTorch parameter counts and throughput for DenseNet-121,
# SqueezeNet, GoogLeNet and NiN.
set -uo pipefail
cd ${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
echo "=== node $(hostname)  $(date) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1

echo; echo "### BUILD zoo smoke (13 vision models, no bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh test/tiny/models_smoketest.chpl models_smoketest --no-bridge || { echo BUILD_SMOKE_FAIL; exit 2; }
echo; echo "### BUILD bench_models (with batch-2 models) ###"
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_BENCH_FAIL; exit 3; }

echo; echo "### RUN zoo smoke (all 13 train) ###"
${CHAI_ROOT}/chai_run.sh ./build/models_smoketest -sDevice=gpu || { echo ZOO_SMOKE_FAIL; exit 4; }

module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${CHAI_ROOT}/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
echo; echo "### PARAM-PARITY (ChAI vs PyTorch param-tensor counts) for batch-2 models ###"
CONFIGS=(
  "densenet121|-sModel=densenet121 -sBatch=16|--model densenet121 --batch 16"
  "squeezenet|-sModel=squeezenet -sBatch=32|--model squeezenet --batch 32"
  "googlenet|-sModel=googlenet -sBatch=16|--model googlenet --batch 16"
  "nin|-sModel=nin -sBatch=64|--model nin --batch 64"
)
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r m chai pt <<< "$cfg"
  echo "--- $m ---"
  echo "  ChAI:    $(${CHAI_ROOT}/chai_run.sh ./build/bench_models $chai -sDevice=gpu -sAdamMode=fused -sNumIters=10 -sWarmupIters=5 2>/dev/null | grep -E '^params=|throughput')"
  echo "  PyTorch: $("$PY" benchmarks/pytorch/bench_models.py $pt --device cuda --adam-mode fused --iters 10 --warmup 5 --threads 1 2>/dev/null | grep -E '^params=|throughput')"
done
echo; echo "=== DONE $(date) ==="
