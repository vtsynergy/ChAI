#!/usr/bin/env bash
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=chai_profile
#SBATCH --output=benchmarks/results_profile_a100/profile_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# Front-end profiling, medium GPT:
#  (1) per-phase host-dispatch breakdown, ChAI vs PyTorch, per-tensor and fused Adam
#  (2) if nsys is on PATH, an nsys trace of each side and a CUDA API time table by component
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
OUT="$ROOT/benchmarks/results_profile_${ARCH}"; mkdir -p "$OUT"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== node $(hostname)  $(date -Iseconds)  ARCH=$ARCH ==="
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

# Build the Chapel profiling bench (bridge_objs comes from sbatch_build_parallel_profile.sh)
echo; echo "[build] bench_profile"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_profile.chpl" bench_profile --no-bridge 2>&1 | tail -6
[[ -x "$ROOT/build/bench_profile" ]] || { echo "BUILD FAILED"; exit 2; }

# (1) Per-phase breakdown: medium GPT, both optimizers, both front ends
D=512; H=8; LY=4; FF=2048; V=512; B=16; L=128; IT=100; WU=30
for adam in pertensor fused; do
  echo; echo "############ per-phase  adam=$adam ############"
  echo "---- ChAI ----"
  "$ROOT/build/bench_profile" -sDevice=gpu -sAdamMode=$adam \
      -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V \
      -sBatch=$B -sSeqLen=$L -sNumIters=$IT -sWarmupIters=$WU -sTag="med_$adam" \
      > "$OUT/chai_phase_${adam}.log" 2>&1 || echo "  chai phase $adam FAIL"
  grep -E "per-phase|zero_grad|forward|loss|backward|optim|HOST|full step|front-end|PHASE" "$OUT/chai_phase_${adam}.log" || tail -5 "$OUT/chai_phase_${adam}.log"

  echo "---- PyTorch ----"
  "$PY" "$ROOT/benchmarks/pytorch/bench_profile.py" --device cuda --adam $adam \
      --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V \
      --batch $B --seq $L --iters $IT --warmup $WU --tag "med_$adam" \
      > "$OUT/pt_phase_${adam}.log" 2>&1 || echo "  pt phase $adam FAIL"
  grep -E "per-phase|zero_grad|forward|loss|backward|optim|HOST|full step|front-end|PHASE" "$OUT/pt_phase_${adam}.log" || tail -5 "$OUT/pt_phase_${adam}.log"
done

# (2) Optional: nsys traces and the CUDA API component table
if command -v nsys >/dev/null 2>&1; then
  echo; echo "############ nsys refresh (fused Adam, warmup 30) ############"
  P="$OUT"
  CHAI_ARGS="-sModel=gpt -sDevice=gpu -sAdamMode=fused -sBatch=$B -sSeqLen=$L -sEmbDim=$D -sNHead=$H -sNumLayers=$LY -sDimFf=$FF -sVocab=$V -sNumIters=30 -sWarmupIters=30"
  PT_ARGS="--model gpt --device cuda --adam-mode fused --batch $B --seq $L --emb-dim $D --n-head $H --num-layers $LY --dim-ff $FF --vocab $V --iters 30 --warmup 30 --threads 1"
  nsys profile -t cuda -o "$P/chai_gpt2" --force-overwrite true "$ROOT/build/bench_models" $CHAI_ARGS >/dev/null 2>&1 || echo "nsys chai failed"
  nsys profile -t cuda -o "$P/pt_gpt2"   --force-overwrite true "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $PT_ARGS >/dev/null 2>&1 || echo "nsys pt failed"
  for name in chai_gpt2 pt_gpt2; do
    if [[ -f "$P/$name.sqlite" ]]; then
      echo; echo "==== $name CUDA-API component table ===="
      sqlite3 -column -header "$P/$name.sqlite" "
        SELECT CASE
          WHEN s.value LIKE 'cudaLaunchKernel%' THEN '1 dispatch+launch'
          WHEN s.value LIKE 'cudaMalloc%' OR s.value LIKE 'cudaFree%' THEN '2 alloc'
          WHEN s.value LIKE 'cudaMemcpy%' OR s.value LIKE 'cudaMemset%' THEN '3 mem xfer/set'
          WHEN s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaDeviceSynchronize%' THEN '4 synchronize'
          ELSE '5 other' END comp,
          COUNT(*) calls, SUM(r.end-r.start)/1000.0 total_us
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        GROUP BY comp ORDER BY comp;" 2>&1 | head -20
      echo "-- GPU busy (control) --"
      sqlite3 -column -header "$P/$name.sqlite" "SELECT COUNT(*) kern, SUM(end-start)/1000.0 gpu_us FROM CUPTI_ACTIVITY_KIND_KERNEL;" 2>&1 | head
      echo "-- steady-state cudaLaunchKernel (<=1ms) --"
      sqlite3 -column -header "$P/$name.sqlite" "SELECT COUNT(*) n, SUM(dur)/1000.0 us, ROUND(AVG(dur),0) avg_ns FROM (SELECT r.end-r.start dur FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaLaunchKernel%' AND (r.end-r.start)<=1000000);" 2>&1 | head
    fi
  done
else
  echo "[nsys not on PATH, skipping trace refresh; per-phase breakdown above is the main result]"
fi

echo; echo "=== ALL DONE $(date -Iseconds) -> $OUT ==="
