#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:15:00
#SBATCH --job-name=h_launch_smoke
#SBATCH --output=benchmarks/harness/results/launch_smoke_a100_2node/job_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Validates the multi-node launcher on 2 exclusive DGX nodes; the steps are in launch_smoke_2node.sh.
# Takes about 40 minutes. Nothing here is a reported timing.
# Slurm copies this file when it is submitted, but launch_smoke_2node.sh is read from disk when the job starts,
# so changes to it made while the job is pending are used.
exec bash ${CHAI_ROOT}/benchmarks/harness/launch_smoke_2node.sh
