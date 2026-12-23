#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=zoo4way
#SBATCH --output=benchmarks/zoo4way_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Builds bench_models_graphs and bench_models (skipped with SKIPBUILD=1), checks CUDA
# graph capture on ResNet-18, ViT and GPT, then runs the 22-model four-way sweep
# (run_zoo_4way.sh) and summarize_zoo_4way.py. Env: ARCH (results label, default a100).
set -uo pipefail
cd ${CHAI_ROOT}
echo "=== node $(hostname)  $(date) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
ARCH="${ARCH:-a100}"

if [ "${SKIPBUILD:-0}" != "1" ]; then
  echo; echo "### BUILD bench_models_graphs (generalized to all 22 models) ###"
  ${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_graphs.chpl bench_models_graphs --no-bridge || { echo BUILD_GRAPHS_FAIL; exit 2; }
  echo; echo "### BUILD bench_models (ensure current) ###"
  ${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_BENCH_FAIL; exit 3; }
else
  echo "### SKIPBUILD=1 -> reusing existing build/bench_models{,_graphs} ###"
fi

echo; echo "### GRAPHS CAPTURE SANITY (resnet18 / vit / gpt) ###"
for m in resnet18 vit gpt; do
  echo "-- graphs $m --"
  if [ "$m" = "gpt" ]; then F="-sModel=gpt -sBatch=16 -sSeqLen=128 -sVocab=512 -sEmbDim=256 -sNHead=8 -sNumLayers=2 -sDimFf=512";
  elif [ "$m" = "vit" ]; then F="-sModel=vit -sBatch=32 -sEmbDim=256 -sNHead=8 -sNumLayers=2 -sDimFf=512";
  else F="-sModel=resnet18 -sBatch=64"; fi
  timeout 200s ${CHAI_ROOT}/chai_run.sh ./build/bench_models_graphs $F -sDevice=gpu -sAdamMode=fused -sNumIters=10 -sWarmupIters=10 2>&1 | grep -E "Capturing|Capture complete|CUDA Graphs|FAIL|graphs throughput" | head -6 || echo "  $m capture FAILED"
done

echo; echo "### FULL 4-WAY SWEEP (22 models) ###"
export ARCH=$ARCH NRUN=2 ITERS=30 WARM=20 CWARM=30
bash benchmarks/scaling/run_zoo_4way.sh

echo; echo "### SUMMARY ###"
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_zoo_4way.py \
  benchmarks/results_zoo4way_$ARCH --num-runs 2
echo; echo "=== ALL DONE $(date) ==="
