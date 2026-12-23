#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Fused-Adam training-step comparison. Five optimizer variants per model:
#   chai_pertensor : ChAI bench_models -sAdamMode=pertensor (torch::optim::Adam, per-tensor loop)
#   chai_fused     : ChAI bench_models -sAdamMode=fused     (at::_fused_adam_, single fused kernel)
#   pt_matched     : PyTorch --adam-mode matched (foreach=False, fused=False): per-tensor, like chai_pertensor
#   pt_default     : PyTorch --adam-mode default (the PyTorch default: foreach multi-tensor on CUDA)
#   pt_fused       : PyTorch --adam-mode fused   (fused=True: the same _fused_adam_ kernel as chai_fused)
# GPT sizes run from d_model 128 to 768; configs match run_4way.sh and run_4way_models.sh.
# summarize_fusedadam.py builds the tables. Env: ARCH (label), NRUN, ITERS, WARM.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
NRUN="${NRUN:-3}"; ITERS="${ITERS:-30}"; WARM="${WARM:-20}"
OUT="$ROOT/benchmarks/results_fusedadam_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

# tag | chai -s flags | pytorch --flags    (GPT: B=16 S=256 V=512)
CONFIGS=(
  "gpt_0p5M|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=128 -sNHead=4 -sNumLayers=2 -sDimFf=512|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 128 --n-head 4 --num-layers 2 --dim-ff 512"
  "gpt_3M|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=256 -sNHead=8 -sNumLayers=4 -sDimFf=1024|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 256 --n-head 8 --num-layers 4 --dim-ff 1024"
  "gpt_25M|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=512 -sNHead=8 -sNumLayers=8 -sDimFf=2048|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 512 --n-head 8 --num-layers 8 --dim-ff 2048"
  "gpt_85M|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "alexnet|-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6|--model alexnet --batch 128 --img-h 224 --img-w 224 --alex-pool 6"
  "lstm|-sModel=lstm -sBatch=64 -sSeqLen=256 -sEmbDim=512 -sHidden=1024 -sNumLayers=2|--model lstm --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2"
  "gru|-sModel=gru -sBatch=64 -sSeqLen=256 -sEmbDim=512 -sHidden=1024 -sNumLayers=2|--model gru --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2"
)

echo "[fusedadam] ARCH=$ARCH NRUN=$NRUN ITERS=$ITERS WARM=$WARM  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r m chai pt <<< "$cfg"
  echo "[fusedadam] $m"
  for r in $(seq 1 "$NRUN"); do
    timeout 400s "$ROOT/build/bench_models" $chai -sDevice=gpu -sAdamMode=pertensor -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_pertensor.log" 2>/dev/null || echo "  $m chai_pertensor FAIL"
    timeout 400s "$ROOT/build/bench_models" $chai -sDevice=gpu -sAdamMode=fused -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_fused.log" 2>/dev/null || echo "  $m chai_fused FAIL"
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $WARM --threads 1 --adam-mode matched \
      > "$OUT/run${r}_${m}_pt_matched.log" 2>/dev/null || echo "  $m pt_matched FAIL"
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $WARM --threads 1 --adam-mode default \
      > "$OUT/run${r}_${m}_pt_default.log" 2>/dev/null || echo "  $m pt_default FAIL"
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $WARM --threads 1 --adam-mode fused \
      > "$OUT/run${r}_${m}_pt_fused.log" 2>/dev/null || echo "  $m pt_fused FAIL"
  done
done
echo "[fusedadam] DONE -> $OUT"
