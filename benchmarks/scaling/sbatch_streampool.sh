#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_spool
#SBATCH --output=benchmarks/results_streampool_h200/spool_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Bounded stream pool sweep, small GPT inference: N tasks share K streams
# (K in 1, 2, 4, 8, 16, and K=N), to see whether fewer streams cut the per-stream
# allocator memory without losing throughput. Records throughput (fwd/s) and peak
# memory. References: stream OFF (default stream) and PyTorch threads.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_streampool_h200"; mkdir -p "$OUT"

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

peak_of_myuser() { local pids; pids=$(pgrep -u "$USER" 2>/dev/null | paste -sd'|' -)
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v p="$pids" '$1 ~ ("^(" p ")$"){s+=$2} END{print s+0}'; }
sample_until() { local peak=0 m p a; while :; do a=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && { a=1; break; }; done
  [[ $a -eq 0 ]] && break; m=$(peak_of_myuser); (( m > peak )) && peak=$m; sleep 0.2; done; echo "$peak"; }
thr_of() { grep PARALLEL "$1" 2>/dev/null | grep -oE "agg_steps_s=[0-9.]+" | head -1 | cut -d= -f2; }
res_of() { grep MEMSTATS "$1" 2>/dev/null | grep -oE "reserved_mb=[0-9]+" | cut -d= -f2; }

D=128; H=4; LY=2; FF=512; V=512; B=16; L=128; IT=40; WU=15
CHB="-sDevice=gpu -sMode=forward -sRunSerial=false -sReportMem=true -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU"
PYARGS="--device cuda --task forward --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V --batch $B --seq $L --iters $IT --warmup $WU"

for N in 8 16; do
  echo; echo "################################ N=$N ################################"
  printf "%-22s %-12s %-12s %-12s\n" "config" "thr(fwd/s)" "total(MB)" "reserved(MB)"

  # PyTorch threads reference
  lg="$OUT/threads_N$N.log"
  "$PY" "$PYB" --mode threads --nmodels $N $PYARGS > "$lg" 2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  tt=$(grep AGG "$lg" | grep -oE "agg_steps_s=[0-9.]+" | cut -d= -f2); tr=$(grep TORCHMEM "$lg" | grep -oE "reserved_mb=[0-9]+" | cut -d= -f2)
  printf "%-22s %-12s %-12s %-12s\n" "PyTorch threads" "${tt:-?}" "$m" "${tr:-?}"

  # coforall stream OFF (default stream)
  lg="$OUT/off_N$N.log"
  "$CH" -sN=$N -sUseStream=false $CHB -sTag="off_$N" > "$lg" 2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  printf "%-22s %-12s %-12s %-12s\n" "coforall stream=OFF" "$(thr_of "$lg")" "$m" "$(res_of "$lg")"

  # bounded stream pool K = 1,2,4,8,16
  for k in 1 2 4 8 16; do
    [[ $k -gt $N ]] && continue
    lg="$OUT/k${k}_N$N.log"
    "$CH" -sN=$N -sUseStream=true -sNumStreams=$k $CHB -sTag="k${k}_$N" > "$lg" 2>&1 &
    p=$!; m=$(sample_until $p); wait $p || true
    printf "%-22s %-12s %-12s %-12s\n" "coforall K=$k streams" "$(thr_of "$lg")" "$m" "$(res_of "$lg")"
  done
  # K=0: one stream per task (the default)
  lg="$OUT/kN_N$N.log"
  "$CH" -sN=$N -sUseStream=true -sNumStreams=0 $CHB -sTag="kN_$N" > "$lg" 2>&1 &
  p=$!; m=$(sample_until $p); wait $p || true
  printf "%-22s %-12s %-12s %-12s\n" "coforall K=N (per-task)" "$(thr_of "$lg")" "$m" "$(res_of "$lg")"
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
