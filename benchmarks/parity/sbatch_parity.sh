#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
#
# Shared-weight loss parity for all model families (or one, MODEL=...), CPU/fp32/SGD.
# The run uses the CPU but links libtorch_cuda, so it needs a node with the CUDA
# driver, for example:
#   sbatch --partition=a100_normal_q --gres=gpu:a100:1 \
#          --output=benchmarks/parity/sbatch_parity.out \
#          benchmarks/parity/sbatch_parity.sh
set -uo pipefail
ROOT=${CHAI_ROOT}
echo "==== parity sweep $(date -Iseconds) ===="
# Rebuild the parity trainer so it matches the current bridge.
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/parity/parity_train.chpl" parity_train 2>&1 | tail -3
bash "$ROOT/benchmarks/parity/run_parity.sh"
echo "==== parity done $(date -Iseconds) ===="
