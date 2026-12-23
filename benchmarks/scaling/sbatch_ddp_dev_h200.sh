#!/bin/bash
#SBATCH --partition=h200_normal_q
#SBATCH --qos=tc_h200_normal_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:h200:4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=ddp_dev_h200
#SBATCH --output=benchmarks/results_ddp_chai/dev_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# DDP development job; the work is in ddp_dev_body.sh (shared with the other GPU type).
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_dev_body.sh
