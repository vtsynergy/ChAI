#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_memprof
#SBATCH --output=benchmarks/results_memprof_h200/memprof_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Breaks down ChAI's GPU memory for small GPT inference. Each cell reports the
# nvidia-smi total (context + reserved) and the caching-allocator peak (live
# allocations + reserved pools); the context is about total - reserved.
# Compares coforall with per-task streams (stream=ON) and without (stream=OFF)
# against PyTorch threads on the shared default stream, to see whether per-task
# streams grow the allocator pools.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_memprof_h200"; mkdir -p "$OUT"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHPL_RT_NUM_THREADS_PER_LOCALE=${SLURM_CPUS_PER_TASK:-20}

echo "=== node $(hostname)  $(date -Iseconds) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
CH="$ROOT/build/bench_parallel"; PYB="$ROOT/benchmarks/pytorch/bench_parallel.py"
[[ -x "$CH" ]] || { echo "bench_parallel missing"; exit 2; }

peak_of_myuser() {
  local pids; pids=$(pgrep -u "$USER" 2>/dev/null | paste -sd'|' -)
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v p="$pids" '$1 ~ ("^(" p ")$"){s+=$2} END{print s+0}'
}
sample_until() { local peak=0 m p a; while :; do a=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && { a=1; break; }; done
  [[ $a -eq 0 ]] && break; m=$(peak_of_myuser); (( m > peak )) && peak=$m; sleep 0.2; done; echo "$peak"; }

D=128; H=4; LY=2; FF=512; V=512; B=16; L=128; IT=40; WU=15
CHARGS="-sDevice=gpu -sMode=forward -sRunSerial=false -sReportMem=true -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU"
PYARGS="--device cuda --task forward --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V --batch $B --seq $L --iters $IT --warmup $WU"

for n in 1 4 8 16; do
  echo; echo "######################## N=$n ########################"

  "$CH" -sN=$n -sUseStream=true  $CHARGS -sTag="son_$n"  > "$OUT/cf_on_N$n.log"  2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  echo "  coforall stream=ON   nvsmi_total=${m} MB   $(grep MEMSTATS "$OUT/cf_on_N$n.log" | sed 's/MEMSTATS //')"

  "$CH" -sN=$n -sUseStream=false $CHARGS -sTag="soff_$n" > "$OUT/cf_off_N$n.log" 2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  echo "  coforall stream=OFF  nvsmi_total=${m} MB   $(grep MEMSTATS "$OUT/cf_off_N$n.log" | sed 's/MEMSTATS //')"

  "$PY" "$PYB" --mode threads --nmodels $n $PYARGS > "$OUT/th_N$n.log" 2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  echo "  PyTorch threads      nvsmi_total=${m} MB   $(grep TORCHMEM "$OUT/th_N$n.log" | sed 's/TORCHMEM //')"
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
