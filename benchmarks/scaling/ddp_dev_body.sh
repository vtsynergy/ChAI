#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Body of the DDP development job (sbatch_ddp_dev.sh = A100, sbatch_ddp_dev_h200.sh = H200).
#  1. build the bridge (dist.cpp) and the two Chapel programs;
#  2. correctness: test/tiny/ddp_parity in both launch modes
#       threads = one process, one Chapel task per GPU (in-process store)
#       procs   = one process per GPU via torchrun --no-python (TCP store)
#  3. smoke comparison ChAI DDP vs PyTorch DDP (ResNet-18, GPT), eager and
#     whole-step CUDA graphs, 1 and 4 GPUs.
# Every run keeps its full log in $LOGD/<name>.log. A run that outlives its
# timeout gets all thread stacks dumped (eu-stack) to $LOGD/<name>.stacks.
set -uo pipefail
ROOT=${CHAI_ROOT}
cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}
LOGD=$ROOT/benchmarks/results_ddp_chai/dev_$JOB
mkdir -p "$LOGD"
echo "=== node $(hostname) $(date -Iseconds) job $JOB ==="
# the A100 and H200 copies of this job race; the first to start cancels the other
for j in $(squeue -u "$USER" -h -t PD -o "%i %j" | awk '$2 ~ /^ddp_dev/ {print $1}'); do
  [ "$j" != "$JOB" ] && scancel "$j" && echo "cancelled pending sibling $j"
done
nvidia-smi --query-gpu=index,name,clocks.max.sm --format=csv,noheader
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN
# Needed for whole-step CUDA-graph capture with NCCL (see the PyTorch CUDA graphs
# notes). Set for every run of both frameworks so eager and graph runs share one
# configuration.
export TORCH_NCCL_ASYNC_ERROR_HANDLING=0
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake
PY=${CHAI_VENV}/bin/python
TR=${CHAI_VENV}/bin/torchrun
NCPU=${SLURM_CPUS_PER_TASK:-32}

echo; echo "### BUILD ###"
$CMAKE -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release "-DTORCH_CUDA_ARCH_LIST=8.0;9.0" 2>&1 | grep -E "ChAI|Error|error"
$CMAKE --build "$ROOT/build" --target bridge_objs -- -j$NCPU 2>&1 | grep -E "error|Error|Built target" | head -40
ar t build/libbridge_objs.a | grep -q dist.cpp.o || { echo "DIST_NOT_IN_ARCHIVE"; exit 2; }
for spec in "test/tiny/ddp_parity.chpl ddp_parity" "benchmarks/chai/bench_models_ddp.chpl bench_models_ddp"; do
  set -- $spec
  ${CHAI_ROOT}/chai_build.sh $1 $2 --no-bridge > "$LOGD/build_$2.log" 2>&1
  [ -x build/$2 ] && [ build/$2 -nt $1 ] && [ build/$2 -nt build/libbridge_objs.a ] \
    && echo "BUILT $2" || { echo "BUILD_FAIL $2"; tail -30 "$LOGD/build_$2.log"; exit 3; }
done

# run_watch <name> <timeout_s> cmd...
run_watch() {
  local name=$1 to=$2; shift 2
  local log=$LOGD/$name.log t=0
  "$@" > "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 2; t=$((t + 2))
    if [ $t -ge $to ]; then
      echo "HANG: still running after ${to}s, stacks in $name.stacks" >> "$log"
      for p in $(pgrep -u "$USER" -f "build/(bench_models_ddp|ddp_parity)"); do
        echo "===== pid $p =====" >> "$LOGD/$name.stacks"
        timeout 60 eu-stack -p $p >> "$LOGD/$name.stacks" 2>&1
      done
      pkill -9 -u "$USER" -f "build/(bench_models_ddp|ddp_parity)"
      kill -9 $pid 2>/dev/null
      break
    fi
  done
  wait $pid 2>/dev/null; local st=$?
  echo "exit=$st secs=$t" >> "$log"
  return $st
}
# summary lines of one log
show() { grep -E "ok  |FAIL|PARITY|ddp world=|throughput:|HANG|error|Error|terminate|Aborted|exit=" "$LOGD/$1.log" \
         | grep -v "^\[bridge\]" | head -${2:-40}; }

rc=0
echo; echo "### CORRECTNESS: ddp_parity ###"
for spec in "threads|2|false|false" "threads|4|false|false" "threads|4|true|true" \
            "procs|4|false|false" "procs|4|true|true"; do
  IFS='|' read -r mode n cl fo <<< "$spec"
  name=parity_${mode}_n${n}_cl${cl}_fo${fo}
  echo; echo "-- $name"
  if [ $mode = threads ]; then
    run_watch $name 300 ./build/ddp_parity -sNGPUs=$n -sChannelsLast=$cl -sFuseOps=$fo
  else
    CHPL_RT_NUM_THREADS_PER_LOCALE=$((NCPU / n)) \
    run_watch $name 300 $TR --standalone --nproc-per-node=$n --no-python \
      ./build/ddp_parity -sChannelsLast=$cl -sFuseOps=$fo
  fi
  [ $? -eq 0 ] || rc=1
  show $name
done

echo; echo "### SMOKE: ChAI DDP vs PyTorch DDP (30 timed iters, per-GPU batch fixed) ###"
for spec in "resnet18|-sBatch=128|--batch 128" \
            "gpt|-sBatch=16 -sSeqLen=256|--batch 16 --seq 256 --vocab 512 --emb-dim 512 --num-layers 8 --n-head 8 --dim-ff 2048"; do
  IFS='|' read -r m cf pf <<< "$spec"
  for n in 1 4; do
    for g in false true; do
      name=chai_${m}_threads_n${n}_g${g}
      echo; echo "-- $name"
      if [ $m = resnet18 ] && [ $n = 4 ] && [ $g = false ]; then
        nvidia-smi dmon -s u -d 1 -c 40 > "$LOGD/$name.dmon" 2>&1 &
      fi
      run_watch $name 240 ./build/bench_models_ddp -sModel=$m $cf -sNGPUs=$n -sGraphs=$g \
        -sChannelsLast=true -sFuseOps=true -sNumIters=30
      show $name 8
      if [ $n -gt 1 ]; then
        name=chai_${m}_procs_n${n}_g${g}
        echo; echo "-- $name"
        CHPL_RT_NUM_THREADS_PER_LOCALE=$((NCPU / n)) \
        run_watch $name 240 $TR --standalone --nproc-per-node=$n --no-python \
          ./build/bench_models_ddp -sModel=$m $cf -sGraphs=$g -sChannelsLast=true -sFuseOps=true -sNumIters=30
        show $name 8
      fi
    done
    for mode in eager cuda-graph; do
      name=pt_${m}_n${n}_${mode}
      flag=""; [ $mode = cuda-graph ] && flag=--cuda-graph
      echo; echo "-- $name"
      run_watch $name 240 $TR --standalone --nproc-per-node=$n benchmarks/pytorch/bench_models_ddp.py \
        --model $m $pf --channels-last --iters 30 $flag
      show $name 8
    done
  done
done
# The GPT 4-GPU thread-mode run again without fused ops, to bisect a hang in that
# configuration
name=chai_gpt_threads_n4_gfalse_nofuse
echo; echo "-- $name"
run_watch $name 240 ./build/bench_models_ddp -sModel=gpt -sBatch=16 -sSeqLen=256 -sNGPUs=4 -sGraphs=false \
  -sFuseOps=false -sNumIters=30
show $name 8
echo; echo "=== DONE rc=$rc $(date -Iseconds) ==="
exit $rc
