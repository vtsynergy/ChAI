#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Samples SM clock, power and throttle reasons (nvidia-smi, every 50 ms) while ChAI
# and PyTorch train MLP-Mixer and ViT, to separate clock effects from kernel effects.
# Output in benchmarks/results_fusion/clock/$TAG/ (clk.csv, marks.txt, limits.txt,
# *.log); clock_summary.py summarizes it. Env: TAG, ITERS (1000).
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
PY=${CHAI_VENV}/bin/python
TAG=${TAG:-a100_$(hostname)}; O=$ROOT/benchmarks/results_fusion/clock/$TAG; mkdir -p $O; : > $O/marks.txt
ITERS=${ITERS:-1000}
export CHAI_SKIP_FWD=1
TX="-sEmbDim=256 -sNHead=8 -sNumLayers=4 -sDimFf=512"; TXPT="--emb-dim 256 --n-head 8 --num-layers 4 --dim-ff 512"
RSN=clocks_event_reasons.active; nvidia-smi --query-gpu=$RSN --format=csv >/dev/null 2>&1 || RSN=clocks_throttle_reasons.active
nvidia-smi --query-gpu=power.limit,clocks.max.sm,clocks.applications.graphics --format=csv | tee $O/limits.txt
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,$RSN \
  --format=csv,noheader,nounits -lms 50 > $O/clk.csv &
SMI=$!
mark() { echo "$1 $(date +%s.%N)" >> $O/marks.txt; }
sleep 2
for rep in 1 2; do
  for m in mlpmixer vit; do
    mark chai_${m}_$rep; ./build/bench_models_graphs -sModel=$m -sBatch=64 $TX -sDevice=gpu -sAdamMode=fused \
        -sNumIters=$ITERS -sWarmupIters=20 -sFuseOps=true 2>&1 | grep throughput | tee -a $O/chai_${m}.log; mark end
    ( cd benchmarks/pytorch && $PY bench_models.py --device cuda --adam-mode fused --compile --compile-mode reduce-overhead \
        --model $m --batch 64 --img-h 32 --img-w 32 $TXPT --warmup 30 --iters $ITERS 2>&1 | grep throughput | tee -a $O/pt_${m}.log ); mark end
    sleep 3
  done
done
kill $SMI
echo "samples: $(wc -l < $O/clk.csv)"
