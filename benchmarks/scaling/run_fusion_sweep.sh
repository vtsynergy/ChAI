#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Conv-net fusion and channels_last sweep: training-step throughput (fwd+bwd+fused
# Adam), CIFAR 32x32 at batch 128 (AlexNet at 224), same configs as run_zoo_4way.sh.
# Per model and run:
#   ChAI graphs  x {base, cl, fuse, cl+fuse}      build/bench_models_graphs
#   ChAI eager   x {base, cl+fuse}                build/bench_models
#   PyTorch      eager, eager+chlast, compile.default, compile.RO (+ PT_EXTRA)
#                (bench_fusion_ablation.py; compile uses Inductor's own layout choice)
# summarize_fusion.py builds the table. Env: ARCH (label), NRUN, ITERS, WARM, MODELS,
# PT_EXTRA (more PyTorch configs), V2_ABLATION=1.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"; NRUN="${NRUN:-2}"; ITERS="${ITERS:-30}"; WARM="${WARM:-20}"
MODELS="${MODELS:-resnet18 resnet34 resnet50 resnet101 resnet152 vgg11 vgg16 vgg19 densenet121 googlenet squeezenet nin alexnet lenet5}"
PT_CONFIGS="eager,eager+chlast,compile.default,compile.RO${PT_EXTRA:+,$PT_EXTRA}"
OUT="$ROOT/benchmarks/results_fusion_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

flags() {  # model -> "chai flags|pytorch flags"
  case "$1" in
    vgg*)    echo "-sModel=$1 -sBatch=128 -sVggPool=1|--model $1 --batch 128 --img-h 32 --img-w 32 --vgg-pool 1" ;;
    alexnet) echo "-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6|--model alexnet --batch 128 --img-h 224 --img-w 224 --alex-pool 6" ;;
    *)       echo "-sModel=$1 -sBatch=128|--model $1 --batch 128 --img-h 32 --img-w 32" ;;
  esac
}

echo "[fusion-sweep] ARCH=$ARCH NRUN=$NRUN ITERS=$ITERS $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
for m in $MODELS; do
  IFS='|' read -r chai pt <<< "$(flags "$m")"
  echo "[fusion-sweep] $m  $(date +%T)"
  for r in $(seq 1 "$NRUN"); do
    VARIANTS=("base false false" "cl true false" "fuse false true" "clfuse true true")
    # V2_ABLATION=1: also cl+fuse without the residual-block fusions
    [ "${V2_ABLATION:-0}" = 1 ] && VARIANTS+=("clfusev2 true true -sFuseResidual=false")
    for v in "${VARIANTS[@]}"; do
      set -- $v
      timeout 500s "$ROOT/build/bench_models_graphs" $chai -sDevice=gpu -sAdamMode=fused -sNumIters=$ITERS \
          -sWarmupIters=$WARM -sChannelsLast=$2 -sFuseOps=$3 ${4:-} \
        > "$OUT/run${r}_${m}_chai_graphs_$1.log" 2>/dev/null || echo "  $m chai_graphs_$1 FAIL"
    done
    for v in "base false false" "clfuse true true"; do
      set -- $v
      timeout 400s "$ROOT/build/bench_models" $chai -sDevice=gpu -sAdamMode=fused -sNumIters=$ITERS \
          -sWarmupIters=$WARM -sChannelsLast=$2 -sFuseOps=$3 \
        > "$OUT/run${r}_${m}_chai_eager_$1.log" 2>/dev/null || echo "  $m chai_eager_$1 FAIL"
    done
    ( cd "$ROOT/benchmarks/pytorch" && timeout 2400s "$PY" bench_fusion_ablation.py $pt \
        --warmup 30 --iters $ITERS --configs "$PT_CONFIGS" ) \
      > "$OUT/run${r}_${m}_pt.log" 2>"$OUT/run${r}_${m}_pt.err" || echo "  $m pt FAIL"
  done
done
echo "[fusion-sweep] DONE -> $OUT $(date +%T)"
