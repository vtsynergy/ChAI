#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:35:00
#SBATCH --job-name=ddp_abl
#SBATCH --output=benchmarks/results_ddp_chai/abl_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Ablation under 4-GPU DDP: ChAI fast path vs ChAI with fusion off vs ChAI with
# fusion and channels-last off, against PyTorch, eager and CUDA-graph modes.
export MODELS=${MODELS:-"resnet18 resnet50 vit gpt85m"} NGPU_LIST=${NGPU_LIST:-4} REPS=${REPS:-2} TAG=ablation
export CFGS=${CFGS:-"chai:eager chainf:eager chaiplain:eager pt:eager chai:graphs chainf:graphs chaiplain:graphs pt:cuda-graph"}
exec bash ${CHAI_ROOT}/benchmarks/scaling/ddp_sweep_body.sh
