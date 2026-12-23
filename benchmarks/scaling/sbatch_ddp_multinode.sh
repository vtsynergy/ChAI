#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --job-name=ddp_mnode
#SBATCH --output=benchmarks/results_ddp_chai/mnode_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Multi-node DDP smoke test (2 nodes x 4 A100). Body: ddp_multinode_body.sh.
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_multinode_body.sh
