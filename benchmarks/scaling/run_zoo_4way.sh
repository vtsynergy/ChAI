#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Four-way training-step throughput for all 22 models of the zoo:
#   chai_eager  : build/bench_models            -sAdamMode=fused
#   chai_graphs : build/bench_models_graphs      -sAdamMode=fused  (CUDA Graphs capture/replay)
#   pt_eager    : bench_models.py --adam-mode fused
#   pt_compile  : bench_models.py --adam-mode fused --compile --compile-mode reduce-overhead
# All four use fused Adam. A run that fails to capture (ChAI graphs) or compile
# (PyTorch) leaves no throughput line, and summarize_zoo_4way.py prints n/a.
# Vision models at CIFAR 32x32; transformers and RNNs at the sequence configs below.
# Env: ARCH (label), NRUN, ITERS, WARM, CWARM (warmup for torch.compile).
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
NRUN="${NRUN:-2}"; ITERS="${ITERS:-30}"; WARM="${WARM:-20}"; CWARM="${CWARM:-30}"
OUT="$ROOT/benchmarks/results_zoo4way_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

Vis128="-sBatch=128"; VisPT="--batch 128 --img-h 32 --img-w 32"
Vgg="-sBatch=128 -sVggPool=1"; VggPT="--batch 128 --img-h 32 --img-w 32 --vgg-pool 1"
TX="-sEmbDim=256 -sNHead=8 -sNumLayers=4 -sDimFf=512"; TXPT="--emb-dim 256 --n-head 8 --num-layers 4 --dim-ff 512"
Seq="-sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=512 -sNHead=8 -sNumLayers=6 -sDimFf=2048"
SeqPT="--batch 16 --seq 256 --vocab 512 --emb-dim 512 --n-head 8 --num-layers 6 --dim-ff 2048"
Rnn="-sBatch=64 -sSeqLen=256 -sEmbDim=512 -sHidden=1024 -sNumLayers=2"
RnnPT="--batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2"

# tag | chai-shared-flags (eager+graphs) | pytorch-flags
CONFIGS=(
  "vgg11|-sModel=vgg11 $Vgg|--model vgg11 $VggPT"
  "vgg13|-sModel=vgg13 $Vgg|--model vgg13 $VggPT"
  "vgg16|-sModel=vgg16 $Vgg|--model vgg16 $VggPT"
  "vgg19|-sModel=vgg19 $Vgg|--model vgg19 $VggPT"
  "resnet18|-sModel=resnet18 $Vis128|--model resnet18 $VisPT"
  "resnet34|-sModel=resnet34 $Vis128|--model resnet34 $VisPT"
  "resnet50|-sModel=resnet50 $Vis128|--model resnet50 $VisPT"
  "resnet101|-sModel=resnet101 $Vis128|--model resnet101 $VisPT"
  "resnet152|-sModel=resnet152 $Vis128|--model resnet152 $VisPT"
  "lenet5|-sModel=lenet5 $Vis128|--model lenet5 $VisPT"
  "alexnet|-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6|--model alexnet --batch 128 --img-h 224 --img-w 224 --alex-pool 6"
  "densenet121|-sModel=densenet121 $Vis128|--model densenet121 $VisPT"
  "squeezenet|-sModel=squeezenet $Vis128|--model squeezenet $VisPT"
  "googlenet|-sModel=googlenet $Vis128|--model googlenet $VisPT"
  "nin|-sModel=nin $Vis128|--model nin $VisPT"
  "mlp|-sModel=mlp $Vis128|--model mlp $VisPT"
  "vit|-sModel=vit -sBatch=64 $TX|--model vit --batch 64 --img-h 32 --img-w 32 $TXPT"
  "mlpmixer|-sModel=mlpmixer -sBatch=64 $TX|--model mlpmixer --batch 64 --img-h 32 --img-w 32 $TXPT"
  "gpt|-sModel=gpt $Seq|--model gpt $SeqPT"
  "bert|-sModel=bert $Seq|--model bert $SeqPT"
  "lstm|-sModel=lstm $Rnn|--model lstm $RnnPT"
  "gru|-sModel=gru $Rnn|--model gru $RnnPT"
)

echo "[zoo4way] ARCH=$ARCH NRUN=$NRUN ITERS=$ITERS  $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r m chai pt <<< "$cfg"
  echo "[zoo4way] $m"
  for r in $(seq 1 "$NRUN"); do
    timeout 400s "$ROOT/build/bench_models" $chai -sDevice=gpu -sAdamMode=fused -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_eager.log" 2>/dev/null || echo "  $m chai_eager FAIL"
    timeout 500s "$ROOT/build/bench_models_graphs" $chai -sDevice=gpu -sAdamMode=fused -sNumIters=$ITERS -sWarmupIters=$WARM \
      > "$OUT/run${r}_${m}_chai_graphs.log" 2>"$OUT/run${r}_${m}_chai_graphs.err" || echo "  $m chai_graphs FAIL (capture?)"
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $WARM --threads 1 --adam-mode fused \
      > "$OUT/run${r}_${m}_pt_eager.log" 2>/dev/null || echo "  $m pt_eager FAIL"
    timeout 700s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $pt --device cuda --iters $ITERS --warmup $CWARM --threads 1 --adam-mode fused --compile --compile-mode reduce-overhead \
      > "$OUT/run${r}_${m}_pt_compile.log" 2>"$OUT/run${r}_${m}_pt_compile.err" || echo "  $m pt_compile FAIL (compile?)"
  done
done
echo "[zoo4way] DONE -> $OUT"
