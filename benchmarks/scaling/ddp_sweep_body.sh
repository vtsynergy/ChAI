#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Single-node DDP scaling sweep: ChAI vs PyTorch DDP, weak scaling (fixed per-GPU
# batch) on 1/2/4/8 GPUs. Wrappers: sbatch_ddp_sweep.sh (A100), sbatch_ddp_sweep_h200.sh.
#   ChAI   eager   one process, one Chapel task per GPU (threads launch)
#   ChAI   graphs  same, whole DDP step captured as one CUDA graph per rank
#   PyTorch eager            torchrun + DDP
#   PyTorch cuda-graph       torchrun + DDP, whole step captured with torch.cuda.graph
#   PyTorch compile-ro       torchrun + torch.compile(DDP, mode="reduce-overhead")
# ChAI runs with ChannelsLast + FuseOps (its default fast path); PyTorch with
# --channels-last (no effect on the transformers). Fused Adam on both sides.
# Uses the binaries already in build/ (no rebuild: two GPU jobs may run at once).
# One RESULT line per run in $OUT/results.txt; full logs in $OUT/<run>.log.
set -uo pipefail
ROOT=${CHAI_ROOT}
cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -oE "A100|H200|H100" | head -1); GPU=${GPU:-gpu}
# Optional env: MODELS="resnet18 resnet50" (subset), CFGS="pt:compile-ro" (subset, in order),
#   REPS (2), NGPU_LIST ("1 2 4 8"), PT_COMPILE_EXTRA="--no-optimize-ddp",
#   TAG=name (added to the results directory)
OUT=$ROOT/benchmarks/results_ddp_chai/sweep_${GPU}_${TAG:+${TAG}_}$JOB
mkdir -p "$OUT"
REPS=${REPS:-2}
NGPU_LIST=${NGPU_LIST:-"1 2 4 8"}
echo "=== DDP sweep $GPU node $(hostname) job $JOB $(date -Iseconds) REPS=$REPS ==="
nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit --format=csv,noheader
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
TR=${CHAI_VENV}/bin/torchrun
for b in bench_models_ddp; do [ -x build/$b ] || { echo "MISSING build/$b"; exit 2; }; done

# model | ChAI flags | PyTorch flags   (per-GPU batch)
SPECS=(
  "resnet18|-sModel=resnet18 -sBatch=128|--model resnet18 --batch 128"
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "vit|-sModel=vit -sBatch=128 -sEmbDim=384 -sNHead=6 -sNumLayers=6 -sDimFf=1536|--model vit --batch 128 --emb-dim 384 --n-head 6 --num-layers 6 --dim-ff 1536"
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
)
ITERS="-sNumIters=50 -sWarmupIters=20"; PITERS="--iters 50 --warmup 20"

# run_watch <name> <timeout_s> cmd...   (kills a hung run, keeps its log)
run_watch() {
  local name=$1 to=$2; shift 2
  local log=$OUT/$name.log t=0
  "$@" > "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 2; t=$((t + 2))
    if [ $t -ge $to ]; then
      echo "HANG: still running after ${to}s" >> "$log"
      pkill -9 -u "$USER" -f "build/bench_models_ddp|bench_models_ddp.py"
      kill -9 $pid 2>/dev/null; break
    fi
  done
  wait $pid 2>/dev/null; local st=$?
  echo "exit=$st secs=$t" >> "$log"
}
# record <model> <n> <fw> <cfg> <rep> <logname>
record() {
  local line mean
  line=$(grep -E "ddp throughput: train=" "$OUT/$6.log" | tail -1)
  mean=$(grep -oE "training step mean= *[0-9.]+" "$OUT/$6.log" | tail -1 | grep -oE "[0-9.]+$")
  if [ -n "$line" ]; then
    local tot per unit
    tot=$(echo "$line" | sed -E 's/.*train= *([0-9.]+).*/\1/')
    per=$(echo "$line" | sed -E 's/.*per_gpu= *([0-9.]+).*/\1/')
    unit=$(echo "$line" | grep -oE "(img|tok)/s" | head -1)
    echo "RESULT gpu=$GPU model=$1 n=$2 fw=$3 cfg=$4 rep=$5 total=$tot per_gpu=$per unit=$unit step_us=$mean" | tee -a "$OUT/results.txt"
  else
    echo "RESULT gpu=$GPU model=$1 n=$2 fw=$3 cfg=$4 rep=$5 FAILED ($(grep -E 'HANG|rror' "$OUT/$6.log" | head -1 | cut -c1-120))" | tee -a "$OUT/results.txt"
  fi
}

CFGS_FWD=${CFGS:-"chai:eager pt:eager chai:graphs pt:cuda-graph pt:compile-ro"}
CFGS_REV=$(echo $CFGS_FWD | tr ' ' '\n' | tac | tr '\n' ' ')
for rep in $(seq 1 $REPS); do
  cfgs=$CFGS_FWD; [ $((rep % 2)) -eq 0 ] && cfgs=$CFGS_REV     # alternate the order to cancel slow drift
  for spec in "${SPECS[@]}"; do
    IFS='|' read -r m cf pf <<< "$spec"
    [ -n "${MODELS:-}" ] && [[ " $MODELS " != *" $m "* ]] && continue
    for n in $NGPU_LIST; do
      for c in $cfgs; do
        fw=${c%%:*}; cfg=${c#*:}; name=${m}_n${n}_${fw}_${cfg}_r$rep
        if [[ $fw == chai* ]]; then
          g=false; [ $cfg = graphs ] && g=true
          # chai = channels-last + fused kernels (default fast path); ablations:
          # chainf = channels-last, fusion off; chaiplain = both off
          case $fw in
            chainf)    lay="-sChannelsLast=true -sFuseOps=false" ;;
            chaiplain) lay="-sChannelsLast=false -sFuseOps=false" ;;
            *)         lay="-sChannelsLast=true -sFuseOps=true" ;;
          esac
          run_watch $name 400 ./build/bench_models_ddp $cf -sNGPUs=$n -sGraphs=$g $lay $ITERS
        else
          flag=""; to=400
          [ $cfg = cuda-graph ] && flag="--cuda-graph --graph-set-to-none"   # set_to_none like ChAI
          [ $cfg = cuda-graph-stn ] && flag="--cuda-graph --graph-set-to-none"
          [ $cfg = compile-ro ] && { flag="--compile --compile-mode reduce-overhead ${PT_COMPILE_EXTRA:-}"; to=900; }
          run_watch $name $to $TR --standalone --nproc-per-node=$n benchmarks/pytorch/bench_models_ddp.py \
            $pf --channels-last $PITERS $flag
        fi
        record $m $n $fw $cfg $rep $name
      done
    done
    nvidia-smi --query-gpu=index,clocks.sm,temperature.gpu,power.draw --format=csv,noheader \
      | tr '\n' ' ' | sed "s/^/CLOCKS after $m rep $rep: /"; echo
  done
done
echo "=== DONE $(date -Iseconds) ==="
