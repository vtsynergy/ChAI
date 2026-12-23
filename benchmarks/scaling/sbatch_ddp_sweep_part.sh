#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --job-name=ddp_part
#SBATCH --output=benchmarks/results_ddp_chai/sweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Partial DDP sweep on part of a node (not exclusive, short wall time so it backfills).
# Pick the subset with env vars (see ddp_sweep_body.sh) and NGPU_LIST <= GPUs requested.
# H200: sbatch --partition=h200_normal_q --qos=tc_h200_normal_short --gres=gpu:h200:4 ...
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_sweep_body.sh
