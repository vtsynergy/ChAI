#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=fusion_abl
#SBATCH --output=benchmarks/results_fusion_ablation/abl_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Runs benchmarks/pytorch/bench_fusion_ablation.py for ResNet-50, VGG16, DenseNet-121
# and GoogLeNet on one A100.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
cd "$ROOT/benchmarks/pytorch"
echo "=== node $(hostname) $(date -Iseconds) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
for spec in "resnet50|" "vgg16|--vgg-pool 1" "densenet121|" "googlenet|"; do
  m="${spec%%|*}"; extra="${spec#*|}"
  echo; echo "######## $m ########"
  $PY bench_fusion_ablation.py --model "$m" $extra
done
echo "=== ALL DONE $(date -Iseconds) ==="
