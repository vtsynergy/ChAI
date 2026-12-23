#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Four-way comparison for the non-GPT models (ResNet50, AlexNet, LSTM, GRU):
#   ChAI eager | ChAI + CUDA Graphs | PyTorch eager | PyTorch torch.compile(reduce-overhead)
# PyTorch uses matched per-tensor Adam. Configs match the real-training campaign
# (sbatch_campaign.sh); summarize_4way_models.py builds the table.
# Env: ARCH (label), NRUN, ITERS, WARM, CWARM (warmup for torch.compile).
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
NRUN="${NRUN:-2}"; ITERS="${ITERS:-30}"; WARM="${WARM:-20}"; CWARM="${CWARM:-40}"
OUT="$ROOT/benchmarks/results_4way_models_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

# model | chai -s flags (shared by eager+graphs) | pytorch --flags
CONFIGS=(
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "alexnet|-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6|--model alexnet --batch 128 --img-h 224 --img-w 224 --alex-pool 6"
  "lstm|-sModel=lstm -sBatch=64 -sSeqLen=256 -sEmbDim=512 -sHidden=1024 -sNumLayers=2|--model lstm --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2"
  "gru|-sModel=gru -sBatch=64 -sSeqLen=256 -sEmbDim=512 -sHidden=1024 -sNumLayers=2|--model gru --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2"
)
echo "[4way-models] ARCH=$ARCH $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r m chai pt <<< "$cfg"
  echo "[4way-models] $m"
  for r in $(seq 1 "$NRUN"); do
    timeout 400s "$ROOT/build/bench_models" $chai -sDevice=gpu -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_eager.log" 2>/dev/null || echo "  $m chai_eager FAIL"
    timeout 400s "$ROOT/build/bench_models_graphs" $chai -sDevice=gpu -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_graphs.log" 2>"$OUT/run${r}_${m}_chai_graphs.err" || echo "  $m chai_graphs FAIL"
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $WARM --threads 1 --adam-mode matched \
      > "$OUT/run${r}_${m}_pt_eager.log" 2>/dev/null || echo "  $m pt_eager FAIL"
    timeout 700s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $CWARM --threads 1 --adam-mode matched --compile --compile-mode reduce-overhead \
      > "$OUT/run${r}_${m}_pt_compile.log" 2>"$OUT/run${r}_${m}_pt_compile.err" || echo "  $m pt_compile FAIL (compile unsupported?)"
  done
done
echo "[4way-models] DONE -> $OUT"
