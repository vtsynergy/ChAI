#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Overlap pass of the torch.compile + DDP diagnosis: nsys traces of 30 timed
# steps on rank 0, then per-step exposed NCCL time and overlap from benchmarks/scaling/ddp_timeline.py.
# Same recipe as benchmarks/scaling/sbatch_ddp_profile.sh. Runs inside the cdiag job (4 GPUs, env_a100.sh sourced).
set -uo pipefail
CHAI_ROOT=${CHAI_ROOT}
PYTHON=${CHAI_VENV}/bin/python
TORCHRUN=${CHAI_VENV}/bin/torchrun
# CDIAG_EXPERIMENT and CDIAG_VARIANTS select the output directory and the variants
OUT=$CHAI_ROOT/benchmarks/harness/results/${CDIAG_EXPERIMENT:-cdiag_a100_4gpu}/nsys_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
cd "$CHAI_ROOT"
PROFILED_STEPS=30
GPU_COUNT=4
echo "=== nsys overlap pass $(date -Iseconds) $(nsys --version 2>&1 | head -1) ==="
NSYS="nsys profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
# only rank 0 runs under nsys
WRAPPER=$OUT/rank0_nsys.sh
cat > "$WRAPPER" <<EOF
#!/bin/bash
if [ "\${LOCAL_RANK:-0}" = 0 ]; then exec $NSYS -o "\$NSYS_OUT" "\$@"; else exec "\$@"; fi
EOF
chmod +x "$WRAPPER"

# shapes as in benchmarks/harness/presets.json
declare -A MODEL_FLAGS=(
  [resnet50]="--model resnet50 --batch 128 --img-h 32 --img-w 32 --num-classes 10 --cifar 1"
  [gpt85m]="--model gpt --batch 16 --seq 256 --vocab 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072 --max-len 512"
)
declare -A VARIANT_FLAGS=(
  [eager]=""
  [split-default]="--compile --compile-mode default --optimize-ddp ddp_optimizer"
  [split-ro]="--compile --compile-mode reduce-overhead --optimize-ddp ddp_optimizer"
  [nosplit-ro]="--compile --compile-mode reduce-overhead --optimize-ddp no_optimization"
  [ca-default]="--compile --compile-mode default --optimize-ddp python_reducer --compiled-autograd"
  [split-ro-notrees]="--compile --compile-mode reduce-overhead --optimize-ddp ddp_optimizer --no-cudagraph-trees"
  [split-ro-markstep]="--compile --compile-mode reduce-overhead --optimize-ddp ddp_optimizer --cudagraph-mark-step"
)
VARIANTS="${CDIAG_VARIANTS:-eager split-default split-ro nosplit-ro ca-default}"

for model in resnet50 gpt85m; do
  timelineArguments=()
  for variant in $VARIANTS; do
    name=${model}_${variant}
    echo "--- $name"
    NSYS_OUT=$OUT/$name CHAI_PROFILE_RANGE=1 timeout -k 15 900 \
      "$TORCHRUN" --standalone --nproc-per-node=$GPU_COUNT --no-python "$WRAPPER" "$PYTHON" \
      benchmarks/pytorch/bench_models_ddp.py ${MODEL_FLAGS[$model]} --channels-last --adam-mode fused \
      --iters $PROFILED_STEPS --warmup 20 ${VARIANT_FLAGS[$variant]} > "$OUT/$name.log" 2>&1
    echo "exit=$?" >> "$OUT/$name.log"
    grep -E "training step mean|exit=" "$OUT/$name.log" | sed "s/^/  /"
    if [ -f "$OUT/$name.nsys-rep" ]; then
      nsys export -t sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" > /dev/null 2>&1
      [ -f "$OUT/$name.sqlite" ] && timelineArguments+=("$variant=$OUT/$name.sqlite")
    fi
  done
  echo; echo "######## $model, $GPU_COUNT GPUs: per-step timeline (rank 0) ########"
  "$PYTHON" benchmarks/scaling/ddp_timeline.py $PROFILED_STEPS "${timelineArguments[@]}" --per-step --top 8 \
    --csv-out "$OUT/timeline_$model.csv" \
    2>&1 | tee "$OUT/timeline_$model.txt"
done
echo "=== nsys overlap pass done $(date -Iseconds) ==="
