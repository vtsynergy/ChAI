#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
#
# Variant-control parity (GPU and Adam only). Builds on the run node, then runs.
#   sbatch --partition=a100_normal_q --gres=gpu:a100:1 \
#          --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004 \
#          --output=benchmarks/tcparity/variants.out \
#          benchmarks/tcparity/sbatch_tcparity_variants.sh
set -uo pipefail
ROOT=${CHAI_ROOT}
echo "==== tcparity-variants $(hostname) $(date -Iseconds) ===="
nvidia-smi -L 2>/dev/null | head -1
bash "${CHAI_ROOT}/chai_build.sh" "$ROOT/benchmarks/tcparity/tcparity_train.chpl" tcparity_train --no-bridge 2>&1 | tail -3
[[ -x "$ROOT/build/tcparity_train" ]] || { echo "BUILD FAILED"; exit 1; }
STEPS="${STEPS:-3000}" MODELS="${MODELS:-gpt alexnet}" bash "$ROOT/benchmarks/tcparity/run_tcparity_variants.sh"
echo "==== tcparity-variants done $(date -Iseconds) ===="
