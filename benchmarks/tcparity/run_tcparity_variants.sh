#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Variant-control run (GPU + Adam, STEPS steps). For gpt and alexnet, from shared
# init and the same batch order, runs ChAI and three PyTorch Adam paths
# (forloop, foreach, fused). |ChAI - PT_forloop| is the cross-framework gap.
# |PT_forloop - PT_foreach| and |PT_forloop - PT_fused| show how far two correct
# PyTorch implementations drift apart, the scale to compare that gap with.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
TC=$ROOT/benchmarks/tcparity
BIN=$ROOT/build/tcparity_train
OUT=$TC/results; mkdir -p "$OUT"
STEPS=${STEPS:-3000}; NB=${NB:-64}
MODELS=${MODELS:-"gpt alexnet"}

declare -A PTD CHD
PTD[gpt]="--batch 8 --seq 32 --vocab 128 --emb-dim 128 --n-head 4 --num-layers 2 --dim-ff 256 --max-len 64"
CHD[gpt]="-sBatch=8 -sSeqLen=32 -sVocab=128 -sEmbDim=128 -sNHead=4 -sNumLayers=2 -sDimFf=256 -sMaxLen=64"
PTD[alexnet]="--batch 8 --img-h 64 --img-w 64 --alex-pool 1 --num-classes 10"
CHD[alexnet]="-sBatch=8 -sImgH=64 -sImgW=64 -sAlexPool=1 -sNumClasses=10"

[[ -x "$BIN" ]] || { echo "missing $BIN"; exit 1; }

for model in $MODELS; do
  DIR=$OUT/dump_$model
  echo "==== dump $model ===="
  $PY "$TC/tcparity_pytorch.py" --mode dump --model "$model" --dir "$DIR" --num-batches "$NB" ${PTD[$model]} || continue
  echo "---- $model chai (cuda adam) ----"
  bash "${CHAI_ROOT}/chai_run.sh" "$BIN" -sModel="$model" -sDir="$DIR" -sSteps="$STEPS" -sLr=0.001 \
      -sOpt=adam -sDevice=gpu -sNumBatches="$NB" ${CHD[$model]} 2>/dev/null > "$OUT/${model}_cuda_adam_run1_chai.loss"
  for impl in forloop foreach fused; do
    out="$OUT/${model}_cuda_adam_run1_pt.loss"; [[ "$impl" != forloop ]] && out="$OUT/${model}_cuda_adam_pt_${impl}.loss"
    echo "---- $model pt ($impl) ----"
    $PY "$TC/tcparity_pytorch.py" --mode train --model "$model" --dir "$DIR" --steps "$STEPS" \
        --lr 0.001 --opt adam --adam-impl "$impl" --device cuda ${PTD[$model]} > "$out" 2>/dev/null
  done
  echo "  $model: chai=$(grep -c loss $OUT/${model}_cuda_adam_run1_chai.loss) pt_forloop=$(grep -c loss $OUT/${model}_cuda_adam_run1_pt.loss) pt_foreach=$(grep -c loss $OUT/${model}_cuda_adam_pt_foreach.loss) pt_fused=$(grep -c loss $OUT/${model}_cuda_adam_pt_fused.loss)"
done
echo "==== variants done $(date -Iseconds) ===="
