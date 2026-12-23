#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --job-name=ddp_stn
#SBATCH --output=benchmarks/results_ddp_chai/stn_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# PyTorch CUDA-graph mode with zero_grad(set_to_none=True), as in the PyTorch docs,
# against set_to_none=False, the sweep default.
export MODELS=${MODELS:-"resnet18 resnet50 vit gpt85m"} NGPU_LIST=${NGPU_LIST:-4} REPS=${REPS:-2} TAG=stn
export CFGS=${CFGS:-"chai:graphs pt:cuda-graph pt:cuda-graph-stn"}
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_sweep_body.sh
