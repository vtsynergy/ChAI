#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Four-way GPT comparison at four parameter sizes:
#   ChAI eager | ChAI + CUDA Graphs | PyTorch eager | PyTorch torch.compile(reduce-overhead)
# Both PyTorch variants use matched per-tensor Adam. summarize_4way.py builds the table.
# Env: ARCH (label), NRUN, ITERS, WARM, CWARM (warmup for torch.compile).
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
ARCH="${ARCH:-a100}"
NRUN="${NRUN:-2}"; ITERS="${ITERS:-30}"; WARM="${WARM:-20}"; CWARM="${CWARM:-40}"
OUT="$ROOT/benchmarks/results_4way_$ARCH"; mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

# tag | d_model | n_head | layers | dim_ff   (batch=16, seq=256, vocab=512)
CONFIGS=(
  "p01_0p5M|128|4|2|512"
  "p02_3M|256|8|4|1024"
  "p03_25M|512|8|8|2048"
  "p04_85M|768|12|12|3072"
)
B=16; S=256; V=512
echo "[4way] ARCH=$ARCH $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r tag d h l ff <<< "$cfg"
  echo "[4way] $tag d=$d L=$l"
  for r in $(seq 1 "$NRUN"); do
    # 1) ChAI eager
    timeout 400s "$ROOT/build/bench_models" -sModel=gpt -sDevice=gpu \
      -sBatch=$B -sSeqLen=$S -sVocab=$V -sEmbDim=$d -sNHead=$h -sNumLayers=$l -sDimFf=$ff \
      -sNumIters=$ITERS -sWarmupIters=$WARM > "$OUT/run${r}_${tag}_chai_eager.log" 2>/dev/null || echo "  chai_eager FAIL"
    # 2) ChAI + CUDA Graphs (full step capture)
    timeout 400s "$ROOT/build/bench_gpt_graphs" -sDevice=gpu -sCaptureMode=step \
      -sBatch=$B -sSeqLen=$S -sVocab=$V -sDModel=$d -sNHead=$h -sNumLayers=$l -sDimFf=$ff \
      -sNumIters=$ITERS -sWarmupIters=$WARM > "$OUT/run${r}_${tag}_chai_graphs.log" 2>"$OUT/run${r}_${tag}_chai_graphs.err" || echo "  chai_graphs FAIL"
    # 3) PyTorch eager (matched Adam)
    timeout 400s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" --model gpt --device cuda \
      --batch $B --seq $S --vocab $V --emb-dim $d --n-head $h --num-layers $l --dim-ff $ff \
      --iters $ITERS --warmup $WARM --threads 1 --adam-mode matched \
      > "$OUT/run${r}_${tag}_pt_eager.log" 2>/dev/null || echo "  pt_eager FAIL"
    # 4) PyTorch torch.compile (reduce-overhead = CUDA Graphs; matched Adam)
    timeout 600s "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" --model gpt --device cuda \
      --batch $B --seq $S --vocab $V --emb-dim $d --n-head $h --num-layers $l --dim-ff $ff \
      --iters $ITERS --warmup $CWARM --threads 1 --adam-mode matched --compile --compile-mode reduce-overhead \
      > "$OUT/run${r}_${tag}_pt_compile.log" 2>"$OUT/run${r}_${tag}_pt_compile.err" || echo "  pt_compile FAIL"
  done
done
echo "[4way] DONE -> $OUT"
