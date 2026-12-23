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
#SBATCH --job-name=fusion_e2e64
#SBATCH --output=benchmarks/results_fusion/e2e64_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Fusion e2e with the fp64 reference. Binary built beforehand
# (build/fusion_e2e_fp64). Both layouts with the residual fusions, then NCHW
# without them (-sFuseResidual=false) for comparison.
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
echo "=== node $(hostname) $(date -Iseconds) ==="
for a in "-sChannelsLast=false" "-sChannelsLast=true" "-sChannelsLast=false -sSeed=7" "-sChannelsLast=true -sSeed=7" "-sChannelsLast=false -sFuseResidual=false"; do
  ./build/fusion_e2e_fp64 -sFuseOps=true $a -sVerbose=false 2>&1 | grep -v "^\[bridge\]"
done
echo "=== DONE $(date -Iseconds) ==="
