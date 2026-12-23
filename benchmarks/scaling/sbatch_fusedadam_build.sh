#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=fa_build
#SBATCH --output=benchmarks/fa_build_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Builds the fused-Adam smoke test (with a bridge rebuild) and bench_models, runs the
# smoke test, then short GPT runs of ChAI (per-tensor and fused Adam) and PyTorch
# (fused Adam) as a quick check before the sweep.
set -uo pipefail
cd ${CHAI_ROOT}
echo "=== node $(hostname)  $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

echo; echo "### BUILD smoke (with bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh test/tiny/fusedadam_smoketest.chpl fusedadam_smoketest || { echo BUILD_SMOKE_FAIL; exit 2; }
echo; echo "### BUILD bench (no bridge rebuild) ###"
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_BENCH_FAIL; exit 3; }

echo; echo "### RUN equivalence smoke (per-tensor vs fused, identical init) ###"
${CHAI_ROOT}/chai_run.sh ./build/fusedadam_smoketest -sDevice=gpu || { echo SMOKE_FAIL; exit 4; }

GPTCFG="-sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=512 -sNHead=8 -sNumLayers=8 -sDimFf=2048"
echo; echo "### SANITY ChAI bench gpt pertensor ###"
${CHAI_ROOT}/chai_run.sh ./build/bench_models -sModel=gpt -sDevice=gpu -sAdamMode=pertensor -sNumIters=20 -sWarmupIters=10 $GPTCFG
echo; echo "### SANITY ChAI bench gpt fused ###"
${CHAI_ROOT}/chai_run.sh ./build/bench_models -sModel=gpt -sDevice=gpu -sAdamMode=fused -sNumIters=20 -sWarmupIters=10 $GPTCFG

echo; echo "### SANITY PyTorch fused adam ###"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:${CHAI_ROOT}/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
${CHAI_VENV}/bin/python benchmarks/pytorch/bench_models.py --model gpt --device cuda \
  --adam-mode fused --iters 20 --warmup 10 --threads 1 \
  --batch 16 --seq 256 --vocab 512 --emb-dim 512 --n-head 8 --num-layers 8 --dim-ff 2048 2>&1 | tail -15

echo; echo "=== ALL DONE $(date) ==="
