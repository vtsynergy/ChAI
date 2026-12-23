#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Parameter-count sweep: GPT scaled from about 1M to 400M params, ChAI vs PyTorch
# (matched per-tensor Adam), fixed batch and sequence length, to measure the
# ChAI/PyTorch speed ratio against model size. summarize_param_sweep.py builds the table.
# Env: ARCH (label), NRUN, ITERS, WARM.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
NRUN="${NRUN:-3}"; ITERS="${ITERS:-40}"; WARM="${WARM:-10}"
OUT="$ROOT/benchmarks/results_paramsweep_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
[[ -x "$ROOT/build/bench_models" ]] || bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_models.chpl" bench_models >/dev/null 2>&1

# tag | d_model | n_head | layers | dim_ff   (batch=16, seq=256, vocab=512 fixed)
CONFIGS=(
  "p01_1M|128|4|2|512"
  "p02_3M|256|8|4|1024"
  "p03_25M|512|8|8|2048"
  "p04_85M|768|12|12|3072"
  "p05_200M|1024|16|16|4096"
  "p06_400M|1280|20|20|5120"
)
B=16; S=256; V=512
echo "[paramsweep] ARCH=$ARCH $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r tag d h l ff <<< "$cfg"
  echo "[paramsweep] $tag  d=$d L=$l"
  for r in $(seq 1 "$NRUN"); do
    timeout --kill-after=30s 400s "$ROOT/build/bench_models" -sModel=gpt -sDevice=gpu \
        -sBatch=$B -sSeqLen=$S -sVocab=$V -sEmbDim=$d -sNHead=$h -sNumLayers=$l -sDimFf=$ff \
        -sNumIters=$ITERS -sWarmupIters=$WARM \
        > "$OUT/run${r}_${tag}_chai.log" 2>"$OUT/run${r}_${tag}_chai.err" || echo "  chai $tag r$r FAIL"
    timeout --kill-after=30s 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" --model gpt --device cuda \
        --batch $B --seq $S --vocab $V --emb-dim $d --n-head $h --num-layers $l --dim-ff $ff \
        --iters $ITERS --warmup $WARM --threads 1 --adam-mode matched \
        > "$OUT/run${r}_${tag}_pt.log" 2>/dev/null || echo "  pt $tag r$r FAIL"
  done
done
echo "[paramsweep] DONE -> $OUT"
