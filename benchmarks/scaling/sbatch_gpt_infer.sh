#!/usr/bin/env bash
#SBATCH --partition=h200_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --job-name=chai_gptinf
#SBATCH --output=benchmarks/results_gptinfer_h200/gptinfer_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Multi-model GPT scaling, N models on one GPU, at three model sizes. ChAI coforall
# runs forward-only inference (no_grad, so the autograd engine is not involved) and
# training for comparison; PyTorch serial, threads and mp run forward only.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
OUT="$ROOT/benchmarks/results_gptinfer_h200"; mkdir -p "$OUT"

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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1

echo; echo "[build] bench_parallel (Mode)"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_parallel.chpl" bench_parallel --no-bridge 2>&1 | tail -6
[[ -x "$ROOT/build/bench_parallel" ]] || { echo "BUILD FAILED"; exit 2; }

# size tag | EmbDim | NHead | Layers | DimFf   (params approx: small~1M, medium~13M, large~85M)
SIZES=( "small|128|4|2|512" "medium|512|8|4|2048" "large|768|12|12|3072" )
NS=(1 2 4 8 16)
IT=40; WU=12; B=16; L=128; V=512

for szspec in "${SIZES[@]}"; do
  IFS='|' read -r sz d h ly ff <<< "$szspec"
  for n in "${NS[@]}"; do
    tag="${sz}_N${n}"
    echo; echo "############ SIZE=$sz (d=$d L=$ly) N=$n ############"

    # ChAI coforall: forward (no_grad inference) and train
    for m in forward train; do
      echo "---- ChAI coforall mode=$m ----"
      timeout 400s "$ROOT/build/bench_parallel" -sN=$n -sDevice=gpu -sUseStream=true -sMode=$m \
          -sEmbDim=$d -sNHead=$h -sNumLayers=$ly -sDimFf=$ff -sVocab=$V \
          -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU -sTag="${tag}_${m}" \
          > "$OUT/chai_${m}_${tag}.log" 2>&1 || echo "  chai $m $tag FAIL"
      grep -E "SERIAL|PARALLEL|SPEEDUP" "$OUT/chai_${m}_${tag}.log" || tail -3 "$OUT/chai_${m}_${tag}.log"
    done

    # PyTorch forward (no_grad): serial, threads, mp
    for mode in serial threads mp; do
      echo "---- PyTorch $mode (forward) ----"
      timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_parallel.py" --mode $mode --nmodels $n \
          --task forward --device cuda --emb-dim $d --n-head $h --num-layers $ly --dim-ff $ff \
          --vocab $V --batch $B --seq $L --iters $IT --warmup $WU \
          > "$OUT/pt_${mode}_forward_${tag}.log" 2>&1 || echo "  pt $mode fwd $tag FAIL"
      grep -E "^AGG" "$OUT/pt_${mode}_forward_${tag}.log" || tail -2 "$OUT/pt_${mode}_forward_${tag}.log"
    done
  done
done
echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
