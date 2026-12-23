#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Multi-node DDP smoke test: ChAI vs PyTorch DDP, one process per GPU, one torchrun
# agent per node (static rendezvous on the first node). ChAI's own TCP store sits on
# MASTER_PORT+1 of the first node. Wrapper: sbatch_ddp_multinode.sh.
# Env: GPUS_PER_NODE (4), REPS (2), PARITY_REPS (1), BUILD_PARITY=1 (rebuild
# ddp_parity first), PARITY_ONLY=1 (stop after the parity runs).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}; NN=$SLURM_JOB_NUM_NODES
GPN=${GPUS_PER_NODE:-4}; W=$((NN * GPN)); REPS=${REPS:-2}
OUT=$ROOT/benchmarks/results_ddp_chai/mnode_${NN}x${GPN}_$JOB; mkdir -p "$OUT"
MA=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
PORT=$((20000 + JOB % 20000))
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export CHPL_RT_NUM_THREADS_PER_LOCALE=$((SLURM_CPUS_PER_TASK / GPN))
TR=${CHAI_VENV}/bin/torchrun
echo "=== multi-node DDP: $NN nodes x $GPN GPUs = $W ranks, nodes $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ') job $JOB ==="
if [ "${BUILD_PARITY:-0}" = 1 ]; then    # rebuild only the parity test (bench binaries untouched)
  ${CHAI_ROOT}/chai_build.sh test/tiny/ddp_parity.chpl ddp_parity --no-bridge > "$OUT/build_ddp_parity.log" 2>&1
  [ build/ddp_parity -nt test/tiny/ddp_parity.chpl ] && echo "BUILT ddp_parity" || { echo BUILD_FAIL; tail -20 "$OUT/build_ddp_parity.log"; exit 3; }
fi
for b in bench_models_ddp ddp_parity; do [ -x build/$b ] || { echo "MISSING build/$b"; exit 2; }; done

# launch <name> <timeout_s> <args after torchrun options...>
launch() {
  local name=$1 to=$2; shift 2; PORT=$((PORT + 3))
  timeout -s TERM -k 15 $to srun --nodes=$NN --ntasks-per-node=1 --kill-on-bad-exit=1 \
    bash -c "exec $TR --nnodes=$NN --node-rank=\$SLURM_NODEID --nproc-per-node=$GPN \
             --master-addr=$MA --master-port=$PORT $*" > "$OUT/$name.log" 2>&1
  echo "exit=$?" >> "$OUT/$name.log"
}
record() {   # <model> <fw> <cfg> <rep> <logname>
  local line mean
  line=$(grep -E "ddp throughput: train=" "$OUT/$5.log" | tail -1)
  mean=$(grep -oE "training step mean= *[0-9.]+" "$OUT/$5.log" | tail -1 | grep -oE "[0-9.]+$")
  if [ -n "$line" ]; then
    echo "RESULT nodes=$NN gpn=$GPN model=$1 n=$W fw=$2 cfg=$3 rep=$4 total=$(echo "$line" | sed -E 's/.*train= *([0-9.]+).*/\1/') per_gpu=$(echo "$line" | sed -E 's/.*per_gpu= *([0-9.]+).*/\1/') unit=$(echo "$line" | grep -oE '(img|tok)/s' | head -1) step_us=$mean" | tee -a "$OUT/results.txt"
  else
    echo "RESULT nodes=$NN model=$1 n=$W fw=$2 cfg=$3 rep=$4 FAILED ($(grep -E 'rror|exit=' "$OUT/$5.log" | head -1 | cut -c1-120))" | tee -a "$OUT/results.txt"
  fi
}

echo "### correctness across nodes"
for pr in $(seq 1 ${PARITY_REPS:-1}); do
for cf in "-sChannelsLast=false -sFuseOps=false" "-sChannelsLast=true -sFuseOps=true"; do
  name=parity_$(echo $cf | tr -d ' =-' | cut -c1-40)_p$pr; launch $name 300 --no-python ./build/ddp_parity $cf
  echo "-- $name"; grep -E "ok  |FAIL|PARITY|step [0-9]+ grad|exit=" "$OUT/$name.log" | grep -v "^\[bridge\]" | head -40
done; done
echo "### NCCL transport"; grep -hoE "NET/[A-Za-z]+[^ ]*|Using network [A-Za-z]+|via NET/[A-Za-z]+" "$OUT"/parity_*.log | sort | uniq -c | head

[ "${PARITY_ONLY:-0}" = 1 ] && { echo "=== DONE (parity only) $(date -Iseconds) ==="; exit 0; }
SPECS=(
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
)
export NCCL_DEBUG=WARN
for rep in $(seq 1 $REPS); do
  cfgs="chai:eager pt:eager chai:graphs pt:cuda-graph"
  [ $((rep % 2)) -eq 0 ] && cfgs="pt:cuda-graph chai:graphs pt:eager chai:eager"
  for spec in "${SPECS[@]}"; do
    IFS='|' read -r m cf pf <<< "$spec"
    for c in $cfgs; do
      fw=${c%%:*}; cfg=${c#*:}; name=${m}_${fw}_${cfg}_r$rep
      if [ $fw = chai ]; then
        g=false; [ $cfg = graphs ] && g=true
        launch $name 400 --no-python ./build/bench_models_ddp $cf -sGraphs=$g -sChannelsLast=true -sFuseOps=true -sNumIters=50 -sWarmupIters=20
      else
        flag=""; [ $cfg = cuda-graph ] && flag="--cuda-graph --graph-set-to-none"
        launch $name 400 benchmarks/pytorch/bench_models_ddp.py $pf --channels-last --iters 50 --warmup 20 $flag
      fi
      record $m $fw $cfg $rep $name
    done
  done
done
echo "=== DONE $(date -Iseconds) ==="
