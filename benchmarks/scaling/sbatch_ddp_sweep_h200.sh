#!/bin/bash
#SBATCH --partition=h200_normal_q
#SBATCH --qos=tc_h200_normal_short
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:h200:8
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=ddp_sweep_h200
#SBATCH --output=benchmarks/results_ddp_chai/sweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Single-node DDP scaling sweep (1/2/4/8 GPUs); the work is in ddp_sweep_body.sh.
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_sweep_body.sh
