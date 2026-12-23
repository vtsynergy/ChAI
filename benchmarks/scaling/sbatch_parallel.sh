#!/usr/bin/env bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=chai_parallel
#SBATCH --output=benchmarks/results_parallel_a100/parallel_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Single-locale parallelism. N independent GPT models trained
# concurrently: ChAI coforall (one process, no GIL) vs PyTorch serial/threads/mp.
# Override arch/gres on the command line for H200:
#   sbatch --partition=h200_normal_q --gres=gpu:h200:1 \
#          --output=.../results_parallel_h200/parallel_%j.out \
#          --export=ALL,ARCH=h200 sbatch_parallel.sh
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
OUT="$ROOT/benchmarks/results_parallel_${ARCH}"; mkdir -p "$OUT"

# ChAI GPU build and run environment
module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
# One libtorch intra-op CPU thread on both sides (PyTorch runs with --threads 1,
# i.e. torch.set_num_threads(1)). Chapel gets enough worker threads that the
# qthreads scheduler does not serialize the N tasks.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CHPL_RT_NUM_THREADS_PER_LOCALE=${SLURM_CPUS_PER_TASK:-32}

echo "=== node $(hostname)  $(date -Iseconds)  ARCH=$ARCH ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
echo "CHPL_RT_NUM_THREADS_PER_LOCALE=$CHPL_RT_NUM_THREADS_PER_LOCALE  OMP_NUM_THREADS=$OMP_NUM_THREADS"

# Build the Chapel parallel bench (bridge_objs comes from sbatch_build_parallel_profile.sh)
echo; echo "[build] bench_parallel"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_parallel.chpl" bench_parallel --no-bridge 2>&1 | tail -6
[[ -x "$ROOT/build/bench_parallel" ]] || { echo "BUILD FAILED"; exit 2; }

# Smoke test before the sweep
echo; echo "[smoke] N=2 small"
"$ROOT/build/bench_parallel" -sN=2 -sDevice=gpu -sEmbDim=128 -sNHead=4 -sNumLayers=2 -sDimFf=512 \
    -sNumIters=5 -sWarmupIters=3 -sTag=smoke 2>&1 | grep -E "RESULT|SPEEDUP|SERIAL|PARALLEL|Error|error" \
    || { echo "SMOKE FAILED"; exit 3; }

# Sweep: model sizes x N x front ends
# size tag | EmbDim | NHead | NumLayers | DimFf
SIZES=(
  "small|128|4|2|512"
  "medium|512|8|4|2048"
)
NS=(1 2 4 8 16)
ITERS=30; WARM=10; B=16; L=128; V=512

for szspec in "${SIZES[@]}"; do
  IFS='|' read -r sz d h ly ff <<< "$szspec"
  for n in "${NS[@]}"; do
    tag="${sz}_N${n}"
    echo; echo "############ SIZE=$sz (d=$d L=$ly) N=$n ############"

    # ChAI: one binary reports both the serial and the parallel aggregate
    echo "---- ChAI coforall ----"
    timeout 400s "$ROOT/build/bench_parallel" -sN=$n -sDevice=gpu \
        -sEmbDim=$d -sNHead=$h -sNumLayers=$ly -sDimFf=$ff -sVocab=$V \
        -sBatch=$B -sSeqLen=$L -sNumIters=$ITERS -sWarmupIters=$WARM -sTag="$tag" \
        > "$OUT/chai_${tag}.log" 2>&1 || echo "  chai $tag FAIL (see log)"
    grep -E "RESULT|SERIAL|PARALLEL|SPEEDUP|EFFIC" "$OUT/chai_${tag}.log" || tail -3 "$OUT/chai_${tag}.log"

    # PyTorch: serial / threads / mp
    for mode in serial threads mp; do
      echo "---- PyTorch $mode ----"
      timeout 500s "$PY" "$ROOT/benchmarks/pytorch/bench_parallel.py" --mode $mode --nmodels $n \
          --device cuda --emb-dim $d --n-head $h --num-layers $ly --dim-ff $ff --vocab $V \
          --batch $B --seq $L --iters $ITERS --warmup $WARM \
          > "$OUT/pt_${mode}_${tag}.log" 2>&1 || echo "  pt $mode $tag FAIL (see log)"
      grep -E "^RESULT|^AGG" "$OUT/pt_${mode}_${tag}.log" || tail -3 "$OUT/pt_${mode}_${tag}.log"
    done
  done
done

echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
