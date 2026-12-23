#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
#
# Training-curve parity: builds the ChAI trainer on the run node (a binary built
# for another node's CPU architecture can crash), then runs the full driver. Submit:
#   sbatch --partition=a100_normal_q --gres=gpu:a100:1 \
#          --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004 \
#          --output=benchmarks/tcparity/sbatch_tcparity.out \
#          benchmarks/tcparity/sbatch_tcparity.sh
set -uo pipefail
ROOT=${CHAI_ROOT}
echo "==== tcparity $(hostname) $(date -Iseconds) ===="
nvidia-smi -L 2>/dev/null | head -1
# Rebuild on this node. --no-bridge keeps the prebuilt bridge_objs (the trainer is Chapel only).
bash "${CHAI_ROOT}/chai_build.sh" "$ROOT/benchmarks/tcparity/tcparity_train.chpl" tcparity_train --no-bridge 2>&1 | tail -4
[[ -x "$ROOT/build/tcparity_train" ]] || { echo "BUILD FAILED, aborting"; exit 1; }
STEPS="${STEPS:-3000}" MODELS="${MODELS:-gpt alexnet}" DEVOPTS="${DEVOPTS:-cuda:adam cuda:sgd cpu:adam}" \
  bash "$ROOT/benchmarks/tcparity/run_tcparity.sh"
echo "==== tcparity done $(date -Iseconds) ===="
