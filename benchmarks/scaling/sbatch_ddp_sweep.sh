#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:a100:8
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=ddp_sweep
#SBATCH --output=benchmarks/results_ddp_chai/sweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Single-node DDP scaling sweep (1/2/4/8 GPUs); the work is in ddp_sweep_body.sh.
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_sweep_body.sh
