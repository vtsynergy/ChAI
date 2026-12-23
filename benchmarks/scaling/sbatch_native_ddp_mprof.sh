#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --job-name=nat_mprof
#SBATCH --output=benchmarks/results_ddp_chai/natp_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Chapel-native DDP engine vs c10d across nodes (GPT-85M, BERT-base), with and
# without NativeGradView:
#   native      gradients copied into / out of the bucket on the comm stream
#   natview     NativeGradView: gradients are bucket slices, comm stream = NCCL only
#   c10d        libtorch's Reducer driven from ChAI
#   pt / ptview PyTorch DDP, gradient_as_bucket_view False / True
# A. parity of the NativeGradView paths (1 node threads, 2 nodes procs; graphs with several buckets)
# B. nsys timelines of local rank 0 on each node: GPT-85M graphs (native, natview, c10d),
#    BERT-base eager (natview, c10d)
# C. per-GPU throughput, 2 nodes x 4 GPUs, 3 interleaved reps; best clean run (ddp_best_clean.py):
#    the nodes are shared, and a run is either clean or disturbed throughout.
# Env: REPS (default 3).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}; NN=$SLURM_JOB_NUM_NODES
GPN=4; W=$((NN * GPN)); REPS=${REPS:-3}
OUT=$ROOT/benchmarks/results_ddp_chai/natp_$JOB; mkdir -p "$OUT"
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST")); MA=${NODES[0]}
PORT=$((20000 + JOB % 20000))
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export CHPL_RT_NUM_THREADS_PER_LOCALE=$((SLURM_CPUS_PER_TASK / GPN))
echo "=== native DDP profile + fixes, $NN nodes x $GPN GPUs, nodes ${NODES[*]} job $JOB $(date -Iseconds) ==="
for b in bench_models_ddp_nat ddp_parity_nat; do [ -x build/$b ] || { echo "MISSING build/$b"; exit 2; }; done

ITERS=30
NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
WRAP=$OUT/localrank0_nsys.sh       # local rank 0 of every node runs under nsys when NSYS_OUT is set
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
show() { echo "-- $1"; grep -E "  ok|FAIL|PARITY|exit=|failed|rror" "$OUT/$1.log" | grep -v "^\[bridge\]" | head -24; }

echo "### A. parity"
FUSED="-sChannelsLast=true -sFuseOps=true"; VIEW="-sEngine=native -sNativeGradView=true"
for spec in "threads_natview|$VIEW" "threads_graph_natview_multibucket|$VIEW -sGraphs=true -sGraphBucketMB=0.05"; do
  IFS='|' read -r name args <<< "$spec"; name=parity_$name
  timeout -s TERM -k 15 300 srun --nodes=1 --ntasks=1 --nodelist=$MA env CHPL_RT_NUM_THREADS_PER_LOCALE=$SLURM_CPUS_PER_TASK ./build/ddp_parity_nat -sNGPUs=4 $args $FUSED \
    > "$OUT/$name.log" 2>&1; echo "exit=$?" >> "$OUT/$name.log"; show $name
done
for spec in "natview|$VIEW" "graph_natview_multibucket|$VIEW -sGraphs=true -sGraphBucketMB=0.05"; do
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
  if [ $fw = pt ] || [ $fw = ptview ]; then
    local flag=""; [ $mode = graphs ] && flag="--cuda-graph --graph-set-to-none"
    [ $fw = ptview ] && flag="$flag --grad-as-bucket-view"
    launch $name 400 $PY benchmarks/pytorch/bench_models_ddp.py $pf --channels-last --iters $it --warmup 20 $flag
  else
    local g=false eng=native ex="-sNativeGradView=false"; [ $mode = graphs ] && g=true
    case $fw in
      c10d) eng=c10d ;;
      natview) ex="-sNativeGradView=true" ;;
      natviewhp) ex="-sNativeGradView=true -sNativeCommPriority=true" ;;
    esac
    launch $name 400 ./build/bench_models_ddp_nat $cf -sEngine=$eng $ex -sGraphs=$g -sChannelsLast=true \
      -sFuseOps=true -sNumIters=$it -sWarmupIters=20 -sProfileRange=$PROF
  fi
}

echo; echo "### B. nsys, local rank 0 of each node ($ITERS steps): GPT-85M graphs, BERT-base eager"
PROF=true; export CHAI_PROFILE_RANGE=1
for job in "gpt85m graphs native" "gpt85m graphs natview" "gpt85m graphs c10d" "bertbase eager natview" "bertbase eager c10d"; do
  set -- $job; name=prof_${1}_${2}_$3; export NSYS_OUT=$OUT/$name
  run1 $name $1 $3 $2 $ITERS
  grep -E "training step mean" "$OUT/$name.log" | sed "s/^/  $name: /"
  for r in "$OUT/${name}"_node*.nsys-rep; do
    [ -f "$r" ] && nsys export -t sqlite --force-overwrite true -o "${r%.nsys-rep}.sqlite" "$r" >/dev/null 2>&1
  done
done
unset NSYS_OUT; export CHAI_PROFILE_RANGE=0; PROF=false
for node in 0 1; do
  echo; echo "######## GPT-85M graphs, node $node: per step (median over steps) ########"
  $PY benchmarks/scaling/ddp_timeline.py $ITERS --per-step \
    "native=$OUT/prof_gpt85m_graphs_native_node$node.sqlite" "natview=$OUT/prof_gpt85m_graphs_natview_node$node.sqlite" \
    "c10d=$OUT/prof_gpt85m_graphs_c10d_node$node.sqlite" 2>&1 | head -30
  echo; echo "######## BERT-base eager, node $node: per step (median over steps) ########"
  $PY benchmarks/scaling/ddp_timeline.py $ITERS --per-step \
    "natview=$OUT/prof_bertbase_eager_natview_node$node.sqlite" "c10d=$OUT/prof_bertbase_eager_c10d_node$node.sqlite" 2>&1 | head -30
done

echo; echo "### C. throughput (per-GPU), $REPS reps"
for rep in $(seq 1 $REPS); do
  for m in gpt85m bertbase resnet50; do
    for mode in graphs eager; do
      cfgs="native natview c10d pt ptview"; [ $((rep % 2)) -eq 0 ] && cfgs="ptview pt c10d natview native"
      for fw in $cfgs; do
        name=tp_${m}_${mode}_${fw}_r$rep
        run1 $name $m $fw $mode 50
        per=$(grep -oE "per_gpu= *[0-9.]+" "$OUT/$name.log" | tail -1 | grep -oE "[0-9.]+$")
        echo "RESULT model=$m n=$W mode=$mode fw=$fw rep=$rep per_gpu=${per:-FAILED}" | tee -a "$OUT/results.txt"
      done
    done
  done
done
$PY benchmarks/scaling/ddp_best_clean.py "$OUT" native,natview,c10d,pt,ptview
echo "=== DONE $(date -Iseconds) ==="
