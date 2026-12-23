#!/bin/bash
#SBATCH --partition=a100_preemptable_q
#SBATCH --qos=tc_a100_preemptable_base
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --job-name=h_launch_precheck
#SBATCH --output=benchmarks/harness/results/launch_precheck_a100_2node/job_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Runs the checks of launch_smoke_2node.sh on 2 shared nodes with 2 GPUs each, to find launch bugs before
# waiting for 2 exclusive nodes. It does not replace the smoke test. The preemptable queue allows 4 GPUs and
# 56 cores per user, so it uses 14 cores per GPU instead of 16.
# SMOKE_SHARED=1: a check that fails because the nodes are shared is counted apart from the failures.
# Takes about 35 minutes.
export SMOKE_EXPERIMENT=launch_precheck_a100_2node SMOKE_GPUS_PER_NODE=2 SMOKE_CORES_PER_GPU=14 SMOKE_SHARED=1
exec bash ${CHAI_ROOT}/benchmarks/harness/launch_smoke_2node.sh
