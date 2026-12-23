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
#SBATCH --job-name=ddp_mprof
#SBATCH --output=benchmarks/results_ddp_chai/mprof_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# ChAI vs PyTorch DDP on 1 node x 4 GPUs and on 2 nodes x 4 GPUs, in one 2-node allocation:
#  A. per-GPU throughput, interleaved reps, with the rep-to-rep spread of each side
#  B. nsys timelines (timed steps only) of local rank 0 on each node, both topologies,
#     analysed by ddp_timeline.py: compute vs NCCL vs exposed NCCL vs idle.
# Env: REPS (default 2).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}; GPN=4; REPS=${REPS:-2}
OUT=$ROOT/benchmarks/results_ddp_chai/mprof_$JOB; mkdir -p "$OUT"
MA=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
PORT=$((20000 + JOB % 20000))
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
export CHPL_RT_NUM_THREADS_PER_LOCALE=$((SLURM_CPUS_PER_TASK / GPN))
echo "=== DDP multi-node profile, nodes $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ') job $JOB $(date -Iseconds) ==="

${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_ddp.chpl bench_models_ddp_prof --no-bridge > "$OUT/build.log" 2>&1
[ build/bench_models_ddp_prof -nt benchmarks/chai/bench_models_ddp.chpl ] && echo "BUILT bench_models_ddp_prof" \
  || { echo BUILD_FAIL; tail -20 "$OUT/build.log"; exit 2; }

ITERS=30
NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
WRAP=$OUT/localrank0_nsys.sh       # local rank 0 of every node runs under nsys
cat > "$WRAP" <<EOF
#!/bin/bash
if [ -n "\${NSYS_OUT:-}" ] && [ "\${LOCAL_RANK:-0}" = 0 ]; then
  exec $NSYS -o "\${NSYS_OUT}_node\${GROUP_RANK:-0}" "\$@"
else exec "\$@"; fi
EOF
chmod +x "$WRAP"

# launch <name> <nodes> <timeout_s> <args after torchrun options...>
launch() {
  local name=$1 nn=$2 to=$3; shift 3; PORT=$((PORT + 3))
  # pin the step to the first nn nodes: the rendezvous lives on the first node ($MA)
  local nl=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -$nn | paste -sd,)
  timeout -s TERM -k 15 $to srun --nodes=$nn --nodelist=$nl --ntasks-per-node=1 --kill-on-bad-exit=1 \
    bash -c "exec $TR --nnodes=$nn --node-rank=\$SLURM_NODEID --nproc-per-node=$GPN \
             --master-addr=$MA --master-port=$PORT --no-python $WRAP $*" > "$OUT/$name.log" 2>&1
  echo "exit=$?" >> "$OUT/$name.log"
}
record() {   # <topo> <model> <fw> <cfg> <rep> <logname>
  local line
  line=$(grep -E "ddp throughput: train=" "$OUT/$6.log" | tail -1)
  if [ -n "$line" ]; then
    echo "RESULT topo=$1 model=$2 fw=$3 cfg=$4 rep=$5 per_gpu=$(echo "$line" | sed -E 's/.*per_gpu= *([0-9.]+).*/\1/') p50_us=$(grep -oE "p50= *[0-9.]+" "$OUT/$6.log" | tail -1 | grep -oE "[0-9.]+$")" | tee -a "$OUT/results.txt"
  else
    echo "RESULT topo=$1 model=$2 fw=$3 cfg=$4 rep=$5 FAILED ($(grep -E 'rror|exit=' "$OUT/$6.log" | head -1 | cut -c1-120))" | tee -a "$OUT/results.txt"
  fi
}
SPECS=(
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
)
spec_of() { for s in "${SPECS[@]}"; do [ "${s%%|*}" = "$1" ] && { echo "$s"; return; }; done; }
# run1 <name> <nodes> <model> <fw> <cfg> <iters>   (fw chai|pt, cfg eager|graphs)
run1() {
  local name=$1 nn=$2 fw=$4 cfg=$5 it=$6 m cf pf
  IFS='|' read -r m cf pf <<< "$(spec_of $3)"
  if [ $fw = chai ]; then
    local g=false; [ $cfg = graphs ] && g=true
    launch $name $nn 240 ./build/bench_models_ddp_prof $cf -sGraphs=$g -sChannelsLast=true -sFuseOps=true \
      -sProfileRange=true -sNumIters=$it -sWarmupIters=20
  else
    local flag=""; [ $cfg = graphs ] && flag="--cuda-graph --graph-set-to-none"
    launch $name $nn 240 $PY benchmarks/pytorch/bench_models_ddp.py $pf --channels-last --iters $it --warmup 20 $flag
  fi
}

echo "### A. throughput (no profiler), $REPS reps, order alternates"
export CHAI_PROFILE_RANGE=0; unset NSYS_OUT
for rep in $(seq 1 $REPS); do
  cfgs="chai:eager pt:eager chai:graphs pt:graphs"
  [ $((rep % 2)) -eq 0 ] && cfgs="pt:graphs chai:graphs pt:eager chai:eager"
  for m in resnet50 bertbase; do
    for nn in 1 2; do
      for c in $cfgs; do
        fw=${c%%:*}; cfg=${c#*:}
        [ $m = bertbase ] && [ $cfg = graphs ] && continue        # BERT: eager only
        name=tp_${m}_${nn}x4_${fw}_${cfg}_r$rep
        run1 $name $nn $m $fw $cfg 50; record ${nn}x4 $m $fw $cfg $rep $name
      done
    done
  done
done
$PY - "$OUT/results.txt" <<'EOF'
import re, sys, statistics as st, collections
D = collections.defaultdict(list)
for l in open(sys.argv[1]):
    d = dict(re.findall(r'(\w+)=(\S+)', l))
    if 'per_gpu' in d: D[(d['model'], d['topo'], d['fw'], d['cfg'])].append(float(d['per_gpu']))
print("model     cfg     topo  ChAI/GPU (spread)   PT/GPU (spread)   ChAI/PT")
for (m, t, fw, c) in sorted(k for k in D if k[2] == 'chai'):
    a, b = D[(m, t, 'chai', c)], D.get((m, t, 'pt', c), [])
    if not b: continue
    sp = lambda v: 100 * (max(v) - min(v)) / st.mean(v)
    print(f"{m:9s} {c:7s} {t:5s} {st.mean(a):9.0f} ({sp(a):3.1f}%)  {st.mean(b):9.0f} ({sp(b):3.1f}%)   {st.mean(a)/st.mean(b):.3f}")
EOF

echo; echo "### B. nsys timelines (local rank 0 of each node)"
for job in "resnet50 eager" "resnet50 graphs" "bertbase eager"; do
  set -- $job; m=$1; cfg=$2
  for nn in 1 2; do
    for fw in chai pt; do
      name=prof_${m}_${nn}x4_${fw}_${cfg}
      export NSYS_OUT=$OUT/$name CHAI_PROFILE_RANGE=1
      run1 $name $nn $m $fw $cfg $ITERS
      grep -E "training step mean" "$OUT/$name.log" | sed "s/^/  $name: /"
      for r in "$OUT/${name}"_node*.nsys-rep; do
        [ -f "$r" ] && nsys export -t sqlite --force-overwrite true -o "${r%.nsys-rep}.sqlite" "$r" >/dev/null 2>&1
      done
    done
  done
  unset NSYS_OUT; export CHAI_PROFILE_RANGE=0
  echo; echo "######## $m $cfg: 1 node x4 (node0) | 2 nodes x4 (node0, node1) ########"
  $PY benchmarks/scaling/ddp_timeline.py $ITERS \
    "ChAI-1x4=$OUT/prof_${m}_1x4_chai_${cfg}_node0.sqlite" "PT-1x4=$OUT/prof_${m}_1x4_pt_${cfg}_node0.sqlite" \
    "ChAI-2x4n0=$OUT/prof_${m}_2x4_chai_${cfg}_node0.sqlite" "PT-2x4n0=$OUT/prof_${m}_2x4_pt_${cfg}_node0.sqlite" \
    "ChAI-2x4n1=$OUT/prof_${m}_2x4_chai_${cfg}_node1.sqlite" "PT-2x4n1=$OUT/prof_${m}_2x4_pt_${cfg}_node1.sqlite"
done
echo "=== DONE $(date -Iseconds) ==="
