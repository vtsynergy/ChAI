#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_mem
#SBATCH --output=benchmarks/results_mem_h200/mem_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Peak GPU memory and throughput for multi-model small GPT inference: ChAI coforall
# and PyTorch threads (one CUDA context) vs PyTorch mp (N contexts). Peak is the
# maximum over time of the summed used_memory of this user's processes; the job has
# the GPU to itself, so no other processes are counted.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_mem_h200"; mkdir -p "$OUT"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHPL_RT_NUM_THREADS_PER_LOCALE=${SLURM_CPUS_PER_TASK:-20}

echo "=== node $(hostname)  $(date -Iseconds) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

# peak GPU memory (MB) of $USER's processes while pid $1 is alive
peak_mem() {
  local wpid=$1 peak=0
  while kill -0 "$wpid" 2>/dev/null; do
    local pids m
    pids=$(pgrep -u "$USER" 2>/dev/null | paste -sd'|' -)
    m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', *' -v p="$pids" '$1 ~ ("^(" p ")$"){s+=$2} END{print s+0}')
    (( m > peak )) && peak=$m
    sleep 0.2
  done
  echo "$peak"
}

D=128; H=4; LY=2; FF=512; V=512; B=16; L=128; IT=40; WU=12   # small GPT
PYARGS="--device cuda --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V --batch $B --seq $L --iters $IT --warmup $WU --task forward"
echo; echo "small GPT (d=$D L=$LY) inference, peak GPU memory (MB) + throughput"
echo "NOTE: coforall AND PyTorch threads are IN-PROCESS (1 CUDA context); only mp is"
echo "      across-process (N contexts). The threads line is the fair in-process baseline."
for n in 1 2 4 8 16; do
  echo; echo "###### N=$n ######"
  # ChAI coforall (forward), in-process, 1 CUDA context
  "$ROOT/build/bench_parallel" -sN=$n -sDevice=gpu -sUseStream=true -sMode=forward \
      -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V \
      -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU -sTag="mem_N$n" \
      > "$OUT/chai_N$n.log" 2>&1 &
  cpeak=$(peak_mem $!); wait
  cthr=$(grep PARALLEL "$OUT/chai_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | head -1 | cut -d= -f2)
  echo "  ChAI coforall (1 ctx): peak=${cpeak} MB   throughput=${cthr:-?} fwd/s"

  # PyTorch threads (forward), in-process, 1 CUDA context (fair in-process baseline)
  "$PY" "$ROOT/benchmarks/pytorch/bench_parallel.py" --mode threads --nmodels $n $PYARGS \
      > "$OUT/ptthreads_N$n.log" 2>&1 &
  tpeak=$(peak_mem $!); wait
  tthr=$(grep AGG "$OUT/ptthreads_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | cut -d= -f2)
  echo "  PyTorch threads (1 ctx): peak=${tpeak} MB   throughput=${tthr:-?} fwd/s"

  # PyTorch mp (forward), across-process, N CUDA contexts
  "$PY" "$ROOT/benchmarks/pytorch/bench_parallel.py" --mode mp --nmodels $n $PYARGS \
      > "$OUT/ptmp_N$n.log" 2>&1 &
  mpeak=$(peak_mem $!); wait
  mthr=$(grep AGG "$OUT/ptmp_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | cut -d= -f2)
  echo "  PyTorch mp ($n ctx):  peak=${mpeak} MB   throughput=${mthr:-?} fwd/s"
  if [[ -n "$cpeak" && -n "$mpeak" && "$cpeak" -gt 0 ]]; then
    echo "  MEMORY RATIO mp/coforall = $(awk -v a=$mpeak -v b=$cpeak 'BEGIN{printf "%.2f", a/b}')x"
    echo "  MEMORY RATIO threads/coforall = $(awk -v a=$tpeak -v b=$cpeak 'BEGIN{printf "%.2f", a/b}')x  (expect ~1: both in-process)"
  fi
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
