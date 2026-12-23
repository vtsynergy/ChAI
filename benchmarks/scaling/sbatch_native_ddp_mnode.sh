#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:50:00
#SBATCH --job-name=nat_mnode
#SBATCH --output=benchmarks/results_ddp_chai/natm_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Chapel-native DDP engine across nodes (2 nodes x 4 A100 = 8 ranks, one process
# per GPU, one torchrun agent per node):
#  1. parity across nodes: native engine with and without overlap, eager and CUDA graphs
#  2. per-GPU throughput: ChAI native vs ChAI c10d vs PyTorch DDP, eager and graphs,
#     interleaved reps; plus BERT-base native without overlap (the model whose
#     cross-node gradient traffic is largest, so overlap matters most)
# Uses build/ddp_parity_nat and build/bench_models_ddp_nat (built by sbatch_native_ddp_dev.sh).
# env: REPS (default 2)
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}; NN=$SLURM_JOB_NUM_NODES
GPN=4; W=$((NN * GPN)); REPS=${REPS:-2}
OUT=$ROOT/benchmarks/results_ddp_chai/natm_$JOB; mkdir -p "$OUT"
MA=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
PORT=$((20000 + JOB % 20000))
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export CHPL_RT_NUM_THREADS_PER_LOCALE=$((SLURM_CPUS_PER_TASK / GPN))
echo "=== native DDP, $NN nodes x $GPN GPUs = $W ranks, nodes $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ') job $JOB $(date -Iseconds) ==="
for b in bench_models_ddp_nat ddp_parity_nat; do [ -x build/$b ] || { echo "MISSING build/$b"; exit 2; }; done

launch() {   # launch <name> <timeout_s> <args after torchrun options...>
  local name=$1 to=$2; shift 2; PORT=$((PORT + 3))
  timeout -s TERM -k 15 $to srun --nodes=$NN --ntasks-per-node=1 --kill-on-bad-exit=1 \
    bash -c "exec $TR --nnodes=$NN --node-rank=\$SLURM_NODEID --nproc-per-node=$GPN \
             --master-addr=$MA --master-port=$PORT $*" > "$OUT/$name.log" 2>&1
  echo "exit=$?" >> "$OUT/$name.log"
}

echo "### parity across nodes"
FUSED="-sChannelsLast=true -sFuseOps=true"
for spec in "native_overlap|-sEngine=native" "native_nooverlap|-sEngine=native -sNativeOverlap=false" \
            "graph_native_overlap|-sEngine=native -sGraphs=true" "graph_c10d|-sEngine=c10d -sGraphs=true"; do
  IFS='|' read -r name args <<< "$spec"; name=parity_$name
  launch $name 300 --no-python ./build/ddp_parity_nat $args $FUSED
  echo "-- $name"; grep -E "  ok|FAIL|PARITY|exit=|failed|rror" "$OUT/$name.log" | grep -v "^\[bridge\]" | head -20
done

SPECS=(
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
)
echo "### throughput (per-GPU), $REPS reps"
for rep in $(seq 1 $REPS); do
  for spec in "${SPECS[@]}"; do
    IFS='|' read -r m cf pf <<< "$spec"
    for mode in eager graphs; do
      cfgs="native c10d pt"; [ $((rep % 2)) -eq 0 ] && cfgs="pt c10d native"
      [ $m = bertbase ] && [ $mode = eager ] && cfgs="$cfgs native0"
      for fw in $cfgs; do
        name=tp_${m}_${mode}_${fw}_r$rep
        if [ $fw = pt ]; then
          flag=""; [ $mode = graphs ] && flag="--cuda-graph --graph-set-to-none"
          launch $name 400 benchmarks/pytorch/bench_models_ddp.py $pf --channels-last --iters 50 --warmup 20 $flag
        else
          g=false; [ $mode = graphs ] && g=true
          eng=native; ov=true; [ $fw = c10d ] && eng=c10d; [ $fw = native0 ] && ov=false
          launch $name 400 --no-python ./build/bench_models_ddp_nat $cf -sEngine=$eng -sNativeOverlap=$ov \
            -sGraphs=$g -sChannelsLast=true -sFuseOps=true -sNumIters=50 -sWarmupIters=20
        fi
        per=$(grep -oE "per_gpu= *[0-9.]+" "$OUT/$name.log" | tail -1 | grep -oE "[0-9.]+$")
        echo "RESULT model=$m n=$W mode=$mode fw=$fw rep=$rep per_gpu=${per:-FAILED}" | tee -a "$OUT/results.txt"
      done
    done
  done
done
$PY - "$OUT/results.txt" <<'EOF'
import re, sys, statistics as st, collections
D = collections.defaultdict(list)
for l in open(sys.argv[1]):
    d = dict(re.findall(r'(\w+)=(\S+)', l))
    try: D[(d['model'], d['mode'], d['fw'])].append(float(d['per_gpu']))
    except (KeyError, ValueError): pass
g = lambda m, mode, fw: st.mean(D[(m, mode, fw)]) if D.get((m, mode, fw)) else float('nan')
print("model     mode    native/PT  c10d/PT  native/c10d  no-overlap/native   (per-GPU means, 8 ranks on 2 nodes)")
for m, mode in sorted({k[:2] for k in D}):
    print(f"{m:9s} {mode:7s} {g(m,mode,'native')/g(m,mode,'pt'):9.3f} {g(m,mode,'c10d')/g(m,mode,'pt'):8.3f} "
          f"{g(m,mode,'native')/g(m,mode,'c10d'):11.3f} {g(m,mode,'native0')/g(m,mode,'native'):18.3f}")
EOF
echo "=== DONE $(date -Iseconds) ==="
