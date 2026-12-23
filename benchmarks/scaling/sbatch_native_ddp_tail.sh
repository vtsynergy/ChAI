#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:55:00
#SBATCH --job-name=nat_tail
#SBATCH --output=benchmarks/results_ddp_chai/natt_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Tapered tail buckets for the Chapel-native DDP engine (NativeGradView on). With
# DDP's 25 MB buckets the last full bucket is ready shortly before the backward
# pass ends, so its all-reduce is exposed. tailNN puts the last NN MB of gradients
# in 5 MB buckets.
#   natview   native engine, DDP bucketing (25 MB, first 1 MB)
#   tail50    + last 50 MB in 5 MB buckets;  tail100: last 100 MB
#   c10d, pt  libtorch Reducer from ChAI, PyTorch DDP
# A. parity with tail buckets (1 node threads, 2 nodes procs; eager and graphs)
# B. nsys GPT-85M graphs: exposed tail per step (ddp_tail.py) and timeline
# C. per-GPU throughput, 3 interleaved reps, best clean run (ddp_best_clean.py)
# Env: REPS (default 3).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}; NN=$SLURM_JOB_NUM_NODES
GPN=4; W=$((NN * GPN)); REPS=${REPS:-3}
OUT=$ROOT/benchmarks/results_ddp_chai/natt_$JOB; mkdir -p "$OUT"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); MA=${NODES[0]}
PORT=$((20000 + JOB % 20000))
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export CHPL_RT_NUM_THREADS_PER_LOCALE=$((SLURM_CPUS_PER_TASK / GPN))
echo "=== native DDP tapered tail buckets, $NN nodes x $GPN GPUs, nodes ${NODES[*]} job $JOB $(date -Iseconds) ==="
for b in bench_models_ddp_nat ddp_parity_nat; do [ -x build/$b ] || { echo "MISSING build/$b"; exit 2; }; done

ITERS=30
NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
WRAP=$OUT/localrank0_nsys.sh
cat > "$WRAP" <<EOF
#!/bin/bash
if [ -n "\${NSYS_OUT:-}" ] && [ "\${LOCAL_RANK:-0}" = 0 ]; then
  exec $NSYS -o "\${NSYS_OUT}_node\${GROUP_RANK:-0}" "\$@"
else exec "\$@"; fi
EOF
chmod +x "$WRAP"

launch() {   # launch <name> <timeout_s> <args after torchrun options...>   (all nodes, procs)
  local name=$1 to=$2; shift 2; PORT=$((PORT + 3))
  timeout -s TERM -k 15 $to srun --nodes=$NN --ntasks-per-node=1 --kill-on-bad-exit=1 \
    bash -c "exec $TR --nnodes=$NN --node-rank=\$SLURM_NODEID --nproc-per-node=$GPN \
             --master-addr=$MA --master-port=$PORT --no-python $WRAP $*" > "$OUT/$name.log" 2>&1
  echo "exit=$?" >> "$OUT/$name.log"
}
show() { echo "-- $1"; grep -E "FAIL|PARITY|exit=|failed|rror" "$OUT/$1.log" | grep -v "^\[bridge\]" | head -12; }

echo "### A. parity (tiny models: last 0.2 MB in 0.02 MB buckets)"
FUSED="-sChannelsLast=true -sFuseOps=true"; TT="-sEngine=native -sNativeTailMB=0.2 -sNativeTailBucketMB=0.02"
for spec in "threads_tail|$TT" "threads_graph_tail|$TT -sGraphs=true -sGraphBucketMB=0.05"; do
  IFS='|' read -r name args <<< "$spec"; name=parity_$name
  timeout -s TERM -k 15 300 srun --nodes=1 --ntasks=1 --nodelist=$MA env CHPL_RT_NUM_THREADS_PER_LOCALE=$SLURM_CPUS_PER_TASK ./build/ddp_parity_nat -sNGPUs=4 $args $FUSED \
    > "$OUT/$name.log" 2>&1; echo "exit=$?" >> "$OUT/$name.log"; show $name
done
for spec in "tail|$TT" "graph_tail|$TT -sGraphs=true -sGraphBucketMB=0.05"; do
  IFS='|' read -r name args <<< "$spec"; name=parity_$name
  launch $name 300 ./build/ddp_parity_nat $args $FUSED; show $name
done

SPECS=(
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
)
spec_of() { for s in "${SPECS[@]}"; do [ "${s%%|*}" = "$1" ] && { echo "$s"; return; }; done; }
run1() {     # run1 <name> <model> <fw> <mode> <iters>
  local name=$1 fw=$3 mode=$4 it=$5 m cf pf
  IFS='|' read -r m cf pf <<< "$(spec_of $2)"
  if [ $fw = pt ]; then
    local flag=""; [ $mode = graphs ] && flag="--cuda-graph --graph-set-to-none"
    launch $name 400 $PY benchmarks/pytorch/bench_models_ddp.py $pf --channels-last --iters $it --warmup 20 $flag
  else
    local g=false eng=native ex="-sNativeGradView=true"; [ $mode = graphs ] && g=true
    case $fw in
      c10d) eng=c10d ;;
      tail50) ex="$ex -sNativeTailMB=50 -sNativeTailBucketMB=5" ;;
      tail100) ex="$ex -sNativeTailMB=100 -sNativeTailBucketMB=5" ;;
    esac
    launch $name 400 ./build/bench_models_ddp_nat $cf -sEngine=$eng $ex -sGraphs=$g -sChannelsLast=true \
      -sFuseOps=true -sNumIters=$it -sWarmupIters=20 -sProfileRange=$PROF
  fi
}

echo; echo "### B. nsys GPT-85M graphs, local rank 0 of each node ($ITERS steps)"
PROF=true; export CHAI_PROFILE_RANGE=1
for fw in natview tail50 tail100; do
  name=prof_gpt85m_graphs_$fw; export NSYS_OUT=$OUT/$name
  run1 $name gpt85m $fw graphs $ITERS
  grep -E "training step mean|buckets=" "$OUT/$name.log" | sort -u | head -2 | sed "s/^/  $name: /"
  for r in "$OUT/${name}"_node*.nsys-rep; do
    [ -f "$r" ] && nsys export -t sqlite --force-overwrite true -o "${r%.nsys-rep}.sqlite" "$r" >/dev/null 2>&1
  done
done
unset NSYS_OUT; export CHAI_PROFILE_RANGE=0; PROF=false
for node in 0 1; do
  echo; echo "######## GPT-85M graphs, node $node ########"
  L=""; for fw in natview tail50 tail100; do L="$L $fw=$OUT/prof_gpt85m_graphs_${fw}_node$node.sqlite"; done
  $PY benchmarks/scaling/ddp_tail.py $L 2>&1 | grep "=="
  $PY benchmarks/scaling/ddp_timeline.py $ITERS --per-step $L 2>&1 | head -9
done

echo; echo "### C. throughput (per-GPU), $REPS reps"
for rep in $(seq 1 $REPS); do
  for m in gpt85m bertbase resnet50; do
    for mode in graphs eager; do
      cfgs="natview tail50 tail100 c10d pt"; [ $((rep % 2)) -eq 0 ] && cfgs="pt c10d tail100 tail50 natview"
      for fw in $cfgs; do
        name=tp_${m}_${mode}_${fw}_r$rep
        run1 $name $m $fw $mode 50
        per=$(grep -oE "per_gpu= *[0-9.]+" "$OUT/$name.log" | tail -1 | grep -oE "[0-9.]+$")
        echo "RESULT model=$m n=$W mode=$mode fw=$fw rep=$rep per_gpu=${per:-FAILED}" >> "$OUT/results.txt"
      done
    done
  done
done
for m in gpt85m bertbase resnet50; do for fw in natview tail50 tail100; do
  echo "  $m $fw $(grep -oE 'buckets= *[0-9]+' "$OUT/tp_${m}_graphs_${fw}_r1.log" | head -1)"; done; done
$PY benchmarks/scaling/ddp_best_clean.py "$OUT" natview,tail50,tail100,c10d,pt
echo "=== DONE $(date -Iseconds) ==="
