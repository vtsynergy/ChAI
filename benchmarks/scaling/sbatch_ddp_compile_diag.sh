#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=ddp_cdiag
#SBATCH --output=benchmarks/results_ddp_chai/cdiag_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Looks into the slowdown of torch.compile(DDP(resnet18), mode=reduce-overhead) against
# eager: recompile and graph-break logs, optimize_ddp off, default mode, no channels_last,
# and 2 GPUs. Logs go to benchmarks/results_ddp_chai/cdiag_<job>/.
ROOT=${CHAI_ROOT}; cd $ROOT
OUT=$ROOT/benchmarks/results_ddp_chai/cdiag_${SLURM_JOB_ID}; mkdir -p $OUT
TR=${CHAI_VENV}/bin/torchrun; PY=${CHAI_VENV}/bin/python
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
B="benchmarks/pytorch/bench_models_ddp.py --model resnet18 --batch 128 --iters 30 --warmup 20"
run() { local n=$1 name=$2; shift 2; echo "== $name"
  timeout 900 $TR --standalone --nproc-per-node=$n $B "$@" > $OUT/$name.log 2>&1
  echo "exit=$?" >> $OUT/$name.log; grep -E "throughput" $OUT/$name.log; }
TORCH_LOGS="recompiles,graph_breaks" run 1 ro_logs --channels-last --compile --compile-mode reduce-overhead
run 1 ro_nooptddp   --channels-last --compile --compile-mode reduce-overhead --no-optimize-ddp
run 1 default       --channels-last --compile --compile-mode default
run 1 ro_nocl       --compile --compile-mode reduce-overhead
run 1 eager         --channels-last
run 2 ro_nooptddp_n2 --channels-last --compile --compile-mode reduce-overhead --no-optimize-ddp
echo "== single-GPU bench_models.py compile-ro (no DDP)"
$PY benchmarks/pytorch/bench_models.py --help 2>&1 | grep -E "channels|compile|iters" | head -5
echo "recompiles:"; grep -c -i recompil $OUT/ro_logs.log; grep -i -A3 recompil $OUT/ro_logs.log | head -30
