#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=fusion_e2e
#SBATCH --output=benchmarks/results_fusion/e2e_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Chapel end-to-end fused-vs-unfused loss check (rebuilds only build/fusion_e2e).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
echo "=== node $(hostname) $(date -Iseconds) ==="
export TORCH_CPP_LOG_LEVEL=ERROR
${CHAI_ROOT}/chai_build.sh test/tiny/fusion_e2e.chpl fusion_e2e || { echo E2E_BUILD_FAIL; exit 3; }
for cl in false true; do
  ${CHAI_ROOT}/chai_run.sh ./build/fusion_e2e -sFuseOps=true -sChannelsLast=$cl 2>&1
done
