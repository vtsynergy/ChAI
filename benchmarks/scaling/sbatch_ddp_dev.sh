#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --job-name=ddp_dev
#SBATCH --output=benchmarks/results_ddp_chai/dev_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# DDP development job; the work is in ddp_dev_body.sh (shared with the other GPU type).
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_dev_body.sh
