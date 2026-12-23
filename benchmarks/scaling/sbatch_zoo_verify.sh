#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=zoo_verify
#SBATCH --output=benchmarks/zoo_verify_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Builds bench_models, then compares ChAI and PyTorch parameter counts and throughput
# for VGG11/16/19, ResNet-18/34/101/152 and LeNet-5.
set -uo pipefail
cd ${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
echo "=== node $(hostname)  $(date) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1

echo; echo "### BUILD bench_models (with new zoo models, no bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_FAIL; exit 2; }
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${CHAI_ROOT}/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

# model | chai flags | pytorch flags
CONFIGS=(
  "vgg11|-sModel=vgg11 -sImgH=224 -sImgW=224 -sVggPool=7 -sBatch=16|--model vgg11 --img-h 224 --img-w 224 --vgg-pool 7 --batch 16"
  "vgg16|-sModel=vgg16 -sImgH=224 -sImgW=224 -sVggPool=7 -sBatch=16|--model vgg16 --img-h 224 --img-w 224 --vgg-pool 7 --batch 16"
  "vgg19|-sModel=vgg19 -sImgH=224 -sImgW=224 -sVggPool=7 -sBatch=16|--model vgg19 --img-h 224 --img-w 224 --vgg-pool 7 --batch 16"
  "resnet18|-sModel=resnet18 -sBatch=64|--model resnet18 --batch 64"
  "resnet34|-sModel=resnet34 -sBatch=64|--model resnet34 --batch 64"
  "resnet101|-sModel=resnet101 -sBatch=64|--model resnet101 --batch 64"
  "resnet152|-sModel=resnet152 -sBatch=64|--model resnet152 --batch 64"
  "lenet5|-sModel=lenet5 -sBatch=64|--model lenet5 --batch 64"
)
echo; echo "### VERIFY (run each; compare ChAI vs PyTorch param-tensor counts + throughput) ###"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r m chai pt <<< "$cfg"
  echo "--- $m ---"
  cp=$(${CHAI_ROOT}/chai_run.sh ./build/bench_models $chai -sDevice=gpu -sAdamMode=fused -sNumIters=10 -sWarmupIters=5 2>/dev/null | grep -E "^params=|throughput")
  pp=$("$PY" benchmarks/pytorch/bench_models.py $pt --device cuda --adam-mode fused --iters 10 --warmup 5 --threads 1 2>/dev/null | grep -E "^params=|throughput")
  echo "  ChAI:    $cp"
  echo "  PyTorch: $pp"
done
echo; echo "=== DONE $(date) ==="
