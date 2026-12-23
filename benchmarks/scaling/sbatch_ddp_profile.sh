#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --job-name=ddp_prof
#SBATCH --output=benchmarks/results_ddp_chai/prof_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# nsys timelines of the timed DDP steps (cudaProfilerStart/Stop around the timed
# loop) for ChAI and PyTorch DDP, eager and CUDA-graph modes, at 1 and 4 GPUs.
# ddp_timeline.py analyses rank 0's GPU: compute vs NCCL vs overlap vs idle, and
# kernel time by category.
# Builds a separate binary (bench_models_ddp_prof) so other jobs' binaries are untouched.
# Env: PROF_MODELS (default "resnet50 gpt85m resnet18"), PROF_N (default "1 4").
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
JOB=${SLURM_JOB_ID:-local}
OUT=$ROOT/benchmarks/results_ddp_chai/prof_$JOB; mkdir -p "$OUT"
PY=${CHAI_VENV}/bin/python; TR=${CHAI_VENV}/bin/torchrun
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
echo "=== DDP profile node $(hostname) job $JOB $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,name,clocks.max.sm --format=csv,noheader; which nsys; nsys --version

${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_ddp.chpl bench_models_ddp_prof --no-bridge > "$OUT/build.log" 2>&1 \
  || { echo BUILD_FAIL; tail -20 "$OUT/build.log"; exit 2; }
echo "BUILT bench_models_ddp_prof"

ITERS=30
NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
# PyTorch: only rank 0 runs under nsys
WRAP=$OUT/rank0_nsys.sh
cat > "$WRAP" <<EOF
#!/bin/bash
if [ "\${LOCAL_RANK:-0}" = 0 ]; then exec $NSYS -o "\$NSYS_OUT" "\$@"; else exec "\$@"; fi
EOF
chmod +x "$WRAP"

SPECS=(
  "resnet18|-sModel=resnet18 -sBatch=128|--model resnet18 --batch 128"
  "resnet50|-sModel=resnet50 -sBatch=128|--model resnet50 --batch 128"
  "vit|-sModel=vit -sBatch=128 -sEmbDim=384 -sNHead=6 -sNumLayers=6 -sDimFf=1536|--model vit --batch 128 --emb-dim 384 --n-head 6 --num-layers 6 --dim-ff 1536"
  "gpt85m|-sModel=gpt -sBatch=16 -sSeqLen=256 -sVocab=512 -sEmbDim=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072|--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072"
)
run() {  # run <name> <timeout> cmd...
  local name=$1 to=$2; shift 2
  timeout -s TERM -k 15 $to "$@" > "$OUT/$name.log" 2>&1; echo "exit=$?" >> "$OUT/$name.log"
  grep -E "training step mean|ddp throughput" "$OUT/$name.log" | sed "s/^/  $name: /"
  [ -f "$OUT/$name.nsys-rep" ] && nsys export -t sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" >/dev/null 2>&1
}
for m in ${PROF_MODELS:-resnet50 gpt85m resnet18}; do
  for spec in "${SPECS[@]}"; do IFS='|' read -r sm cf pf <<< "$spec"; [ "$sm" = "$m" ] && break; done
  for n in ${PROF_N:-1 4}; do
    for mode in eager graphs; do
      g=false; flag=""; [ $mode = graphs ] && { g=true; flag=--cuda-graph; }
      run chai_${m}_n${n}_$mode 300 $NSYS -o "$OUT/chai_${m}_n${n}_$mode" ./build/bench_models_ddp_prof $cf \
        -sNGPUs=$n -sGraphs=$g -sChannelsLast=true -sFuseOps=true -sProfileRange=true -sNumIters=$ITERS -sWarmupIters=20
      export NSYS_OUT=$OUT/pt_${m}_n${n}_$mode CHAI_PROFILE_RANGE=1
      run pt_${m}_n${n}_$mode 300 \
        $TR --standalone --nproc-per-node=$n --no-python "$WRAP" $PY benchmarks/pytorch/bench_models_ddp.py \
        $pf --channels-last --iters $ITERS --warmup 20 $flag
    done
    echo; echo "######## $m n=$n ########"
    $PY benchmarks/scaling/ddp_timeline.py $ITERS \
      "ChAI-eager=$OUT/chai_${m}_n${n}_eager.sqlite" "PT-eager=$OUT/pt_${m}_n${n}_eager.sqlite" \
      "ChAI-graphs=$OUT/chai_${m}_n${n}_graphs.sqlite" "PT-cudagraph=$OUT/pt_${m}_n${n}_graphs.sqlite" --top 12
  done
done
rm -f "$OUT"/*.nsys-rep.tmp
echo "=== DONE $(date -Iseconds) ==="
