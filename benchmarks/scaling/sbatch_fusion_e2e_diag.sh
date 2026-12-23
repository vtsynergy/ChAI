#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=fusion_diag
#SBATCH --output=benchmarks/results_fusion/e2ediag_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Fused-gradient accuracy against the fp64 reference: 6 seeds x 2 layouts for each
# model in DIAG_MODELS. Per-parameter lines are flagged "<<<" when the fused error
# exceeds 10x the unfused one.
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
for m in ${DIAG_MODELS:-VGG11-BN VGG11-noBN ResNet18}; do
  for seed in 1 2 3 4 5 6; do
    for cl in false true; do
      ./build/fusion_e2e_fp64 -sFuseOps=true -sChannelsLast=$cl -sVerbose=false -sOnly=$m -sSeed=$seed -sPerParam=true 2>&1 \
        | grep -E "<<<|  $m:" | sed -E "s/^/seed=$seed cl=$cl /; s/  \| controls \(unfused\): cudnn-vs-native-BN rel=0.0//; s/ 1-ulp-input rel=[0-9.e-]+//"
    done
  done
done
