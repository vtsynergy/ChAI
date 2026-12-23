#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Multi-model throughput sweep: ChAI vs PyTorch with its default Adam and with
# matched per-tensor Adam, over several model families and sizes. Writes per-run
# logs that summarize_models.py aggregates.
#
# Env: ARCH=a100|h200 (label only), NUM_RUNS (default 3), NUM_ITERS (50),
#      WARMUP (10), RESULTS_DIR (default results_models_$ARCH), DEVICE (gpu),
#      REBUILD=1 (rebuild bench_models).
set -uo pipefail
ROOT=${CHAI_ROOT}
ARCH="${ARCH:-a100}"
NUM_RUNS="${NUM_RUNS:-3}"
NUM_ITERS="${NUM_ITERS:-50}"
WARMUP="${WARMUP:-10}"
DEVICE="${DEVICE:-gpu}"
RESULTS_DIR="${RESULTS_DIR:-$ROOT/benchmarks/results_models_$ARCH}"
PY=${CHAI_VENV}/bin/python
mkdir -p "$RESULTS_DIR"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0   >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR   # silences the per-step cuDNN RNN weights-not-contiguous warning

CHAI_BIN=$ROOT/build/bench_models

echo "[sweep] ARCH=$ARCH GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
# Build only if missing or REBUILD=1. The binary runs on any GPU type (libtorch
# dispatches at run time), so A100 and H200 jobs share one build and must not
# rebuild into build/ at the same time.
if [[ ! -x "$CHAI_BIN" || "${REBUILD:-0}" == "1" ]]; then
  echo "[sweep] building bench_models"
  bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_models.chpl" bench_models >/dev/null 2>"$RESULTS_DIR/build.err" \
    || { echo "BUILD FAILED (see $RESULTS_DIR/build.err)"; tail -5 "$RESULTS_DIR/build.err"; exit 2; }
else
  echo "[sweep] using pre-built $CHAI_BIN"
fi

# config tag | chai flags | pytorch flags
CONFIGS=(
  "resnet50_cifar_b64|-sModel=resnet50 -sBatch=64 -sImgH=32 -sImgW=32 -sCifar=true|--model resnet50 --batch 64 --img-h 32 --img-w 32 --cifar 1"
  "resnet50_in224_b32|-sModel=resnet50 -sBatch=32 -sImgH=224 -sImgW=224 -sCifar=false|--model resnet50 --batch 32 --img-h 224 --img-w 224 --cifar 0"
  "alexnet_in224_b64|-sModel=alexnet -sBatch=64 -sImgH=224 -sImgW=224 -sAlexPool=6|--model alexnet --batch 64 --img-h 224 --img-w 224 --alex-pool 6"
  "lstm_h512_b32|-sModel=lstm -sBatch=32 -sSeqLen=128 -sEmbDim=256 -sHidden=512 -sNumLayers=2|--model lstm --batch 32 --seq 128 --emb-dim 256 --hidden 512 --num-layers 2"
  "gru_h512_b32|-sModel=gru -sBatch=32 -sSeqLen=128 -sEmbDim=256 -sHidden=512 -sNumLayers=2|--model gru --batch 32 --seq 128 --emb-dim 256 --hidden 512 --num-layers 2"
  "gpt_small_b16|-sModel=gpt -sBatch=16 -sSeqLen=128 -sEmbDim=256 -sNHead=8 -sNumLayers=2 -sDimFf=1024 -sVocab=512|--model gpt --batch 16 --seq 128 --emb-dim 256 --n-head 8 --num-layers 2 --dim-ff 1024 --vocab 512"
  "gpt_base_b16|-sModel=gpt -sBatch=16 -sSeqLen=128 -sEmbDim=512 -sNHead=8 -sNumLayers=4 -sDimFf=2048 -sVocab=512|--model gpt --batch 16 --seq 128 --emb-dim 512 --n-head 8 --num-layers 4 --dim-ff 2048 --vocab 512"
  "gpt_large_b16|-sModel=gpt -sBatch=16 -sSeqLen=128 -sEmbDim=768 -sNHead=12 -sNumLayers=6 -sDimFf=3072 -sVocab=512|--model gpt --batch 16 --seq 128 --emb-dim 768 --n-head 12 --num-layers 6 --dim-ff 3072 --vocab 512"
)

for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r tag chai_flags pt_flags <<< "$cfg"
  echo "[sweep] === $tag ==="
  for r in $(seq 1 "$NUM_RUNS"); do
    timeout --kill-after=30s 600s "$CHAI_BIN" $chai_flags -sDevice=$DEVICE \
        -sNumIters=$NUM_ITERS -sWarmupIters=$WARMUP \
        > "$RESULTS_DIR/run${r}_${tag}_chai.log" 2>"$RESULTS_DIR/run${r}_${tag}_chai.err" || echo "  chai $tag run $r FAILED"
    timeout --kill-after=30s 600s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt_flags \
        --device cuda --iters $NUM_ITERS --warmup $WARMUP --threads 1 --adam-mode default \
        > "$RESULTS_DIR/run${r}_${tag}_pt_default.log" 2>/dev/null || echo "  pt-default $tag run $r FAILED"
    timeout --kill-after=30s 600s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt_flags \
        --device cuda --iters $NUM_ITERS --warmup $WARMUP --threads 1 --adam-mode matched \
        > "$RESULTS_DIR/run${r}_${tag}_pt_matched.log" 2>/dev/null || echo "  pt-matched $tag run $r FAILED"
    echo "  run $r done"
  done
done
echo "[sweep] DONE -> $RESULTS_DIR"
