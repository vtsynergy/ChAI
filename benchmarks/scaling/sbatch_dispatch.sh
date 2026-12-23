#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_dispatch
#SBATCH --output=benchmarks/results_dispatch_h200/dispatch_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Host-dispatch parallelism: ChAI coforall vs PyTorch serial, threads (GIL) and mp,
# with op=add_inplace (dispatch only, no allocation) and op=matmul (dispatch plus
# allocator lock), each with the native and the cudaMallocAsync allocator.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_dispatch_h200"; mkdir -p "$OUT"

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

echo; echo "[build] bench_dispatch"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_dispatch.chpl" bench_dispatch --no-bridge 2>&1 | tail -8
[[ -x "$ROOT/build/bench_dispatch" ]] || { echo "BUILD FAILED"; exit 2; }

DIM=256; OPS=20000; NS=(1 2 4 8 16)

for op in add_inplace matmul; do
  for alloc in native async; do
    if [[ "$alloc" == "async" ]]; then export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
    else unset PYTORCH_CUDA_ALLOC_CONF; fi
    for n in "${NS[@]}"; do
      tag="${op}_${alloc}_N${n}"
      echo; echo "########## op=$op alloc=$alloc N=$n ##########"
      echo "---- ChAI coforall ----"
      timeout 300s "$ROOT/build/bench_dispatch" -sN=$n -sDevice=gpu -sOp=$op -sDim=$DIM \
          -sOpsPerTask=$OPS -sUseStream=true -sTag="$tag" \
          > "$OUT/chai_${tag}.log" 2>&1 || echo "  chai $tag FAIL"
      grep -E "SERIAL|PARALLEL|SPEEDUP" "$OUT/chai_${tag}.log" || tail -3 "$OUT/chai_${tag}.log"
      for mode in serial threads mp; do
        echo "---- PyTorch $mode ----"
        timeout 300s "$PY" "$ROOT/benchmarks/pytorch/bench_dispatch.py" --mode $mode --nworkers $n \
            --device cuda --op $op --dim $DIM --ops $OPS \
            > "$OUT/pt_${mode}_${tag}.log" 2>&1 || echo "  pt $mode $tag FAIL"
        grep -E "^AGG" "$OUT/pt_${mode}_${tag}.log" || tail -2 "$OUT/pt_${mode}_${tag}.log"
      done
    done
  done
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
