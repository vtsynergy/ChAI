#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_matrix
#SBATCH --output=benchmarks/results_matrix_h200/matrix_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Throughput and peak GPU memory for a 2x2 of launch styles, small GPT inference:
#   in-process (1 CUDA ctx):  Chapel coforall | PyTorch threads
#   multi-process (N ctx):    Chapel N procs  | PyTorch mp
# "Chapel N procs" runs N independent single-locale bench_parallel processes, one
# model each, as a stand-in for N co-locales (a Chapel locale is an OS process, and
# the models are independent, so no inter-locale communication is needed).
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_matrix_h200"; mkdir -p "$OUT"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHPL_RT_NUM_THREADS_PER_LOCALE=${SLURM_CPUS_PER_TASK:-24}

echo "=== node $(hostname)  $(date -Iseconds) ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
CH="$ROOT/build/bench_parallel"
[[ -x "$CH" ]] || { echo "bench_parallel missing"; exit 2; }
PYB="$ROOT/benchmarks/pytorch/bench_parallel.py"

# Summed GPU memory (MB) of this user's processes. The job has the GPU to itself,
# so no other processes are counted.
peak_of_myuser() {
  local pids; pids=$(pgrep -u "$USER" 2>/dev/null | paste -sd'|' -)
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v p="$pids" '$1 ~ ("^(" p ")$"){s+=$2} END{print s+0}'
}
# sample peak MB while any pid in "$@" is alive
sample_until() {
  local peak=0 m alive p
  while : ; do
    alive=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && { alive=1; break; }; done
    [[ $alive -eq 0 ]] && break
    m=$(peak_of_myuser); (( m > peak )) && peak=$m
    sleep 0.2
  done
  echo "$peak"
}

D=128; H=4; LY=2; FF=512; V=512; B=16; L=128; IT=40; WU=15
CHARGS="-sDevice=gpu -sUseStream=true -sMode=forward -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU"
PYARGS="--device cuda --task forward --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V --batch $B --seq $L --iters $IT --warmup $WU"

echo "small GPT (d=$D L=$LY) inference; per-cell throughput (fwd/s) + peak GPU mem (MB)"
for n in 1 2 4 8 16; do
  echo; echo "###### N=$n ######"

  # (1) Chapel coforall, in-process, 1 ctx
  "$CH" -sN=$n $CHARGS -sTag="cf_$n" > "$OUT/coforall_N$n.log" 2>&1 &
  p=$!; cf_mem=$(sample_until $p); wait $p || true
  cf_thr=$(grep PARALLEL "$OUT/coforall_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | head -1 | cut -d= -f2)

  # (2) PyTorch threads, in-process, 1 ctx
  "$PY" "$PYB" --mode threads --nmodels $n $PYARGS > "$OUT/threads_N$n.log" 2>&1 &
  p=$!; th_mem=$(sample_until $p); wait $p || true
  th_thr=$(grep AGG "$OUT/threads_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | cut -d= -f2)

  # (3) Chapel N independent processes, multi-process, N ctx (stand-in for N locales)
  pids=()
  for ((i=0;i<n;i++)); do
    "$CH" -sN=1 -sRunSerial=false $CHARGS -sTag="np_${n}_$i" > "$OUT/chnp_${n}_$i.log" 2>&1 &
    pids+=($!)
  done
  cnp_mem=$(sample_until "${pids[@]}"); wait || true
  cnp_thr=$(for ((i=0;i<n;i++)); do grep PARALLEL "$OUT/chnp_${n}_$i.log" 2>/dev/null | grep -oE "agg_steps_s=[0-9.]+" | head -1 | cut -d= -f2; done | awk '{s+=$1} END{print s+0}')

  # (4) PyTorch mp, multi-process, N ctx
  "$PY" "$PYB" --mode mp --nmodels $n $PYARGS > "$OUT/mp_N$n.log" 2>&1 &
  p=$!; mp_mem=$(sample_until $p); wait $p || true
  mp_thr=$(grep AGG "$OUT/mp_N$n.log" | grep -oE "agg_steps_s=[0-9.]+" | cut -d= -f2)

  echo "MATRIX N=$n coforall_thr=${cf_thr:-0} coforall_mem=${cf_mem} threads_thr=${th_thr:-0} threads_mem=${th_mem} chnp_thr=${cnp_thr:-0} chnp_mem=${cnp_mem} mp_thr=${mp_thr:-0} mp_mem=${mp_mem}"
  printf "  %-28s thr=%-9s mem=%s MB\n" "Chapel coforall (in-proc,1ctx)"  "${cf_thr:-?}"  "${cf_mem}"
  printf "  %-28s thr=%-9s mem=%s MB\n" "PyTorch threads (in-proc,1ctx)"  "${th_thr:-?}"  "${th_mem}"
  printf "  %-28s thr=%-9s mem=%s MB\n" "Chapel N-proc (multi,${n}ctx)"    "${cnp_thr:-?}" "${cnp_mem}"
  printf "  %-28s thr=%-9s mem=%s MB\n" "PyTorch mp (multi,${n}ctx)"       "${mp_thr:-?}"  "${mp_mem}"
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
