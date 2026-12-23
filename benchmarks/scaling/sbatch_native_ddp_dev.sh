#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:50:00
#SBATCH --job-name=nat_ddp
#SBATCH --output=benchmarks/results_ddp_chai/native_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Chapel-native DDP engine (BridgeDist.NativeDDP), development check:
#  1. build the bridge (dist_native.cpp) + separate binaries (ddp_parity_nat,
#     bench_models_ddp_nat): binaries other jobs use are not touched
#  2. parity: native engine (gradients copied / gradients as bucket slices),
#     threads (one process, 4 GPUs) and processes (torchrun, 4 ranks), eager and
#     CUDA graphs with several buckets; c10d engine as a control
#  3. throughput (processes, 4 GPUs): native, natview, c10d, PyTorch DDP with and
#     without gradient_as_bucket_view, eager and CUDA graphs; best clean run
# Env: REPS (default 2).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}
OUT=$ROOT/benchmarks/results_ddp_chai/native_$JOB; mkdir -p "$OUT"
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
echo "=== native DDP dev, node $(hostname) job $JOB $(date -Iseconds) ==="

# (re)build only what is stale: bridge archive, then each binary
stale() { local bin=$1; shift; [ -x "$bin" ] || return 0; for f in "$@"; do [ "$f" -nt "$bin" ] && return 0; done; return 1; }
NB=--no-bridge; stale build/libbridge_objs.a bridge/lib/*.cpp bridge/include/*.h && NB=""
SRC="lib/BridgeDist.chpl lib/Bridge.chpl build/libbridge_objs.a"
if [ -n "$NB" ] && ! stale build/ddp_parity_nat $SRC test/tiny/ddp_parity.chpl; then echo "ddp_parity_nat up to date"
else ${CHAI_ROOT}/chai_build.sh test/tiny/ddp_parity.chpl ddp_parity_nat $NB > "$OUT/build_parity.log" 2>&1
     stale build/ddp_parity_nat $SRC test/tiny/ddp_parity.chpl && { echo BUILD_FAIL parity; grep -iE "error|undefined" "$OUT/build_parity.log" | head -30; exit 2; }; fi
if ! stale build/bench_models_ddp_nat $SRC benchmarks/chai/bench_models_ddp.chpl; then echo "bench_models_ddp_nat up to date"
else ${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_ddp.chpl bench_models_ddp_nat --no-bridge > "$OUT/build_bench.log" 2>&1
     stale build/bench_models_ddp_nat $SRC benchmarks/chai/bench_models_ddp.chpl && { echo BUILD_FAIL bench; grep -iE "error" "$OUT/build_bench.log" | head -30; exit 2; }; fi
echo "BINARIES READY"

run() {  # run <name> <timeout> cmd...
  local name=$1 to=$2; shift 2
  timeout -s TERM -k 15 $to "$@" > "$OUT/$name.log" 2>&1; echo "exit=$?" >> "$OUT/$name.log"
}
echo "### parity"
P() {  # P <name> args...   (threads launch, 4 GPUs)
  local name=$1; shift; run $name 300 ./build/ddp_parity_nat -sNGPUs=4 "$@"
  echo "-- $name"; grep -E "  ok|FAIL|PARITY|exit=|failed|what\(\)" "$OUT/$name.log" | head -24
}
FUSED="-sChannelsLast=true -sFuseOps=true"; PLAIN="-sChannelsLast=false -sFuseOps=false"
VIEW="-sEngine=native -sNativeGradView=true"; MB="-sGraphs=true -sGraphBucketMB=0.05"
P parity_natview_plain $VIEW $PLAIN
P parity_natview_fused $VIEW $FUSED
P parity_native_fused -sEngine=native -sNativeGradView=false $FUSED
P parity_graph_natview_mb $VIEW $MB $FUSED
P parity_graph_native_mb -sEngine=native -sNativeGradView=false $MB $FUSED
P parity_graph_c10d_mb -sEngine=c10d $MB $FUSED
name=parity_procs_natview
run $name 300 $TR --standalone --nproc-per-node=4 --no-python ./build/ddp_parity_nat $VIEW $FUSED
echo "-- $name"; grep -E "  ok|FAIL|PARITY|exit=|failed|what\(\)" "$OUT/$name.log" | head -24
name=parity_procs_graph_natview_mb
run $name 300 $TR --standalone --nproc-per-node=4 --no-python ./build/ddp_parity_nat $VIEW $MB $FUSED
echo "-- $name"; grep -E "  ok|FAIL|PARITY|exit=|failed|what\(\)" "$OUT/$name.log" | head -24

echo "### throughput (4 GPUs, procs), ${REPS:-2} reps"
SPECS=(
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "bertbase|-sModel=bert -sBatch=32 -sSeqLen=128 -sVocab=30522 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model bert --batch 32 --seq 128 --vocab 30522 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
)
export CHPL_RT_NUM_THREADS_PER_LOCALE=8
for rep in $(seq 1 ${REPS:-2}); do
  for spec in "${SPECS[@]}"; do
    IFS='|' read -r m cf pf <<< "$spec"
    for mode in graphs eager; do
      cfgs="native natview c10d pt ptview"; [ $((rep % 2)) -eq 0 ] && cfgs="ptview pt c10d natview native"
      for fw in $cfgs; do
        name=tp_${m}_n4_${mode}_${fw}_r$rep
        if [ $fw = pt ] || [ $fw = ptview ]; then
          flag=""; [ $mode = graphs ] && flag="--cuda-graph --graph-set-to-none"
          [ $fw = ptview ] && flag="$flag --grad-as-bucket-view"
          run $name 400 $TR --standalone --nproc-per-node=4 benchmarks/pytorch/bench_models_ddp.py \
            $pf --channels-last --iters 50 --warmup 20 $flag
        else
          g=false; [ $mode = graphs ] && g=true
          eng=native; ex="-sNativeGradView=false"; [ $fw = c10d ] && eng=c10d; [ $fw = natview ] && ex="-sNativeGradView=true"
          run $name 400 $TR --standalone --nproc-per-node=4 --no-python ./build/bench_models_ddp_nat $cf \
            -sEngine=$eng $ex -sGraphs=$g -sChannelsLast=true -sFuseOps=true -sNumIters=50 -sWarmupIters=20
        fi
        per=$(grep -oE "per_gpu= *[0-9.]+" "$OUT/$name.log" | tail -1 | grep -oE "[0-9.]+$")
        echo "RESULT model=$m n=4 mode=$mode fw=$fw rep=$rep per_gpu=${per:-FAILED}" >> "$OUT/results.txt"
      done
    done
  done
done
$PY benchmarks/scaling/ddp_best_clean.py "$OUT" native,natview,c10d,pt,ptview
echo "=== DONE $(date -Iseconds) ==="
