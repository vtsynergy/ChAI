#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_alloc
#SBATCH --output=benchmarks/results_scale_h200/alloc_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Tests whether the caching-allocator lock limits ChAI coforall (stream=ON): the
# default native caching allocator vs PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
# (stream-ordered, less cross-stream lock contention). If throughput rises toward
# the PyTorch mp throughput, the allocator mutex is the bottleneck.
# PYTORCH_CUDA_ALLOC_CONF is read by c10, so it applies to the ChAI/LibTorch binary too.
set -uo pipefail
ROOT=${CHAI_ROOT}
OUT="$ROOT/benchmarks/results_scale_h200"; mkdir -p "$OUT"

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
[[ -x "$ROOT/build/bench_parallel" ]] || { echo "bench_parallel missing"; exit 2; }

SIZES=( "small|128|4|2|512" "medium|512|8|4|2048" )
NS=(1 2 4 8 16)
ITERS=50; WARM=15; B=16; L=128; V=512

for szspec in "${SIZES[@]}"; do
  IFS='|' read -r sz d h ly ff <<< "$szspec"
  for n in "${NS[@]}"; do
    tag="${sz}_N${n}"
    echo; echo "############ SIZE=$sz N=$n ############"
    for alloc in native async; do
      echo "---- ChAI coforall stream=ON alloc=$alloc ----"
      if [[ "$alloc" == "async" ]]; then
        export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
      else
        unset PYTORCH_CUDA_ALLOC_CONF
      fi
      timeout 400s "$ROOT/build/bench_parallel" -sN=$n -sDevice=gpu -sUseStream=true \
          -sEmbDim=$d -sNHead=$h -sNumLayers=$ly -sDimFf=$ff -sVocab=$V \
          -sBatch=$B -sSeqLen=$L -sNumIters=$ITERS -sWarmupIters=$WARM -sTag="${tag}_${alloc}" \
          > "$OUT/chai_${alloc}_${tag}.log" 2>&1 || echo "  alloc=$alloc $tag FAIL"
      grep -E "PARALLEL|SPEEDUP" "$OUT/chai_${alloc}_${tag}.log" || tail -3 "$OUT/chai_${alloc}_${tag}.log"
    done
  done
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
