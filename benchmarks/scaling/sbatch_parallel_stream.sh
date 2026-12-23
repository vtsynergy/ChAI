#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_par_stream
#SBATCH --output=benchmarks/results_parallel_stream_h200/stream_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Single-locale parallelism with per-task CUDA streams: ChAI coforall with
# stream OFF and ON vs PyTorch serial, threads and mp. Override for A100:
#   sbatch --partition=a100_normal_q --gres=gpu:a100:1 --no-requeue \
#          --output=.../results_parallel_stream_a100/stream_%j.out \
#          --export=ALL,ARCH=a100 sbatch_parallel_stream.sh
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-h200}"
OUT="$ROOT/benchmarks/results_parallel_stream_${ARCH}"; mkdir -p "$OUT"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHPL_RT_NUM_THREADS_PER_LOCALE=${SLURM_CPUS_PER_TASK:-20}

echo "=== node $(hostname)  $(date -Iseconds)  ARCH=$ARCH ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

# bridge_objs comes from the CPU build job (sbatch_build_parallel_profile.sh), hence --no-bridge
echo; echo "[build] bench_parallel"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_parallel.chpl" bench_parallel --no-bridge 2>&1 | tail -6
[[ -x "$ROOT/build/bench_parallel" ]] || { echo "BUILD FAILED"; exit 2; }

# Smoke test: the stream path builds and runs at N=4 with the small model
echo; echo "[smoke] N=4 small stream=true"
"$ROOT/build/bench_parallel" -sN=4 -sDevice=gpu -sEmbDim=128 -sNHead=4 -sNumLayers=2 -sDimFf=512 \
    -sNumIters=8 -sWarmupIters=4 -sUseStream=true -sTag=smoke 2>&1 | grep -E "RESULT|SPEEDUP|Error|error" \
    || { echo "SMOKE FAILED"; exit 3; }

SIZES=( "small|128|4|2|512" "medium|512|8|4|2048" )
NS=(1 2 4 8 16)
ITERS=30; WARM=10; B=16; L=128; V=512

for szspec in "${SIZES[@]}"; do
  IFS='|' read -r sz d h ly ff <<< "$szspec"
  for n in "${NS[@]}"; do
    tag="${sz}_N${n}"
    echo; echo "############ SIZE=$sz (d=$d L=$ly) N=$n ############"
    # ChAI coforall: stream OFF (shared default stream) then ON (per-task stream)
    for us in false true; do
      echo "---- ChAI coforall stream=$us ----"
      timeout 400s "$ROOT/build/bench_parallel" -sN=$n -sDevice=gpu \
          -sEmbDim=$d -sNHead=$h -sNumLayers=$ly -sDimFf=$ff -sVocab=$V \
          -sBatch=$B -sSeqLen=$L -sNumIters=$ITERS -sWarmupIters=$WARM \
          -sUseStream=$us -sTag="$tag" \
          > "$OUT/chai_s${us}_${tag}.log" 2>&1 || echo "  chai stream=$us $tag FAIL"
      grep -E "RESULT|SERIAL|PARALLEL|SPEEDUP|EFFIC" "$OUT/chai_s${us}_${tag}.log" || tail -3 "$OUT/chai_s${us}_${tag}.log"
    done
    # PyTorch serial/threads/mp (reference)
    for mode in serial threads mp; do
      echo "---- PyTorch $mode ----"
      timeout 500s "$PY" "$ROOT/benchmarks/pytorch/bench_parallel.py" --mode $mode --nmodels $n \
          --device cuda --emb-dim $d --n-head $h --num-layers $ly --dim-ff $ff --vocab $V \
          --batch $B --seq $L --iters $ITERS --warmup $WARM \
          > "$OUT/pt_${mode}_${tag}.log" 2>&1 || echo "  pt $mode $tag FAIL"
      grep -E "^RESULT|^AGG" "$OUT/pt_${mode}_${tag}.log" || tail -3 "$OUT/pt_${mode}_${tag}.log"
    done
  done
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
