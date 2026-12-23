#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=fusion_prof
#SBATCH --output=benchmarks/results_fusion/profile_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Kernel-level comparison of ChAI Graphs (cl+fuse) and torch.compile(reduce-overhead)
# for the models in PROF_MODELS (default AlexNet, GoogLeNet). nsys traces only the
# timed iterations (cudaProfilerStart/Stop) and expands CUDA-graph nodes;
# kernel_breakdown.py buckets the kernels. Builds a separate binary
# (bench_models_graphs_prof) so a sweep running at the same time keeps its executables.
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
PY=${CHAI_VENV}/bin/python
OUT=$ROOT/benchmarks/results_fusion/profile; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
STEPS=20
echo "=== node $(hostname) $(date -Iseconds) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1

${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_graphs.chpl bench_models_graphs_prof || { echo BUILD_FAIL; exit 2; }

NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
TX="-sEmbDim=256 -sNHead=8 -sNumLayers=4 -sDimFf=512"; TXPT="--emb-dim 256 --n-head 8 --num-layers 4 --dim-ff 512"
SEQ="-sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=512 -sNHead=8 -sNumLayers=6 -sDimFf=2048"
SEQPT="--batch 16 --seq 256 --vocab 512 --emb-dim 512 --n-head 8 --num-layers 6 --dim-ff 2048"
BM="bench_models.py --device cuda --adam-mode fused --compile --compile-mode reduce-overhead"
spec_of() {  # model -> "chai flags|pytorch script + flags" (conv: run_fusion_sweep.sh; transformers: run_zoo_4way.sh)
  case "$1" in
    vgg*)    echo "-sModel=$1 -sBatch=128 -sVggPool=1|bench_fusion_ablation.py --configs compile.RO --model $1 --batch 128 --img-h 32 --img-w 32 --vgg-pool 1" ;;
    alexnet) echo "-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6|bench_fusion_ablation.py --configs compile.RO --model alexnet --batch 128 --img-h 224 --img-w 224 --alex-pool 6" ;;
    vit|mlpmixer) echo "-sModel=$1 -sBatch=64 $TX|$BM --model $1 --batch 64 --img-h 32 --img-w 32 $TXPT" ;;
    gpt|bert) echo "-sModel=$1 $SEQ|$BM --model $1 $SEQPT" ;;
    *)       echo "-sModel=$1 -sBatch=128|bench_fusion_ablation.py --configs compile.RO --model $1 --batch 128 --img-h 32 --img-w 32" ;;
  esac
}
for m in ${PROF_MODELS:-alexnet googlenet}; do
  spec="$m|$(spec_of $m)"
  IFS='|' read -r m chai pt <<< "$spec"
  echo; echo "######## $m ########"
  $NSYS -o "$OUT/chai_$m" ./build/bench_models_graphs_prof $chai -sDevice=gpu -sAdamMode=fused \
      -sNumIters=$STEPS -sWarmupIters=20 -sChannelsLast=true -sFuseOps=true -sProfileRange=true 2>&1 | grep -E "throughput|FAIL"
  ( cd benchmarks/pytorch && CHAI_PROFILE_RANGE=1 $NSYS -o "$OUT/pt_$m" $PY $pt \
      --warmup 30 --iters $STEPS 2>&1 | grep -E "compile.RO|throughput|FAILED|Error" )
  for s in chai pt; do
    nsys stats -r cuda_gpu_kern_sum -f csv -o "$OUT/${s}_$m" "$OUT/${s}_$m.nsys-rep" >/dev/null 2>&1
  done
  $PY benchmarks/scaling/kernel_breakdown.py $STEPS "ChAI=$OUT/chai_${m}_cuda_gpu_kern_sum.csv" \
      "PT-RO=$OUT/pt_${m}_cuda_gpu_kern_sum.csv" --top 25
done
echo "=== DONE $(date -Iseconds) ==="
