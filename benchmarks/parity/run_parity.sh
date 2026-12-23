#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Shared-weight loss parity for all model families (or one, MODEL=...).
# For each model PyTorch dumps seed-0 weights and data (.bin), then PyTorch and
# ChAI each train K steps of plain SGD from those weights (CPU, fp32, eval mode),
# and compare.py checks that the loss curves agree within TOL.
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
PDIR=$ROOT/benchmarks/parity
BIN=$ROOT/build/parity_train
TOL="${TOL:-1e-3}"

# Build the ChAI parity trainer if missing.
[[ -x "$BIN" ]] || bash ${CHAI_ROOT}/chai_build.sh "$PDIR/parity_train.chpl" parity_train >/dev/null 2>&1

# tag | model | steps | lr | PT flags | ChAI -s flags (dims; input/target shapes come from .bin)
CONFIGS=(
  "gpt|gpt|20|0.05|--batch 4 --seq 16 --vocab 64 --emb-dim 64 --n-head 4 --num-layers 2 --dim-ff 128 --max-len 64|-sBatch=4 -sSeqLen=16 -sVocab=64 -sEmbDim=64 -sNHead=4 -sNumLayers=2 -sDimFf=128 -sMaxLen=64"
  "lstm|lstm|20|0.5|--batch 4 --seq 16 --vocab 64 --emb-dim 64 --hidden 64 --num-layers 2|-sBatch=4 -sSeqLen=16 -sVocab=64 -sEmbDim=64 -sHidden=64 -sNumLayers=2"
  "gru|gru|20|0.5|--batch 4 --seq 16 --vocab 64 --emb-dim 64 --hidden 64 --num-layers 2|-sBatch=4 -sSeqLen=16 -sVocab=64 -sEmbDim=64 -sHidden=64 -sNumLayers=2"
  "alexnet|alexnet|15|0.05|--batch 4 --img-h 64 --img-w 64 --alex-pool 1 --num-classes 10|-sBatch=4 -sNumClasses=10 -sAlexPool=1"
  "resnet50|resnet50|5|0.05|--batch 2 --img-h 32 --img-w 32 --cifar 1 --num-classes 10|-sBatch=2 -sNumClasses=10 -sCifar=true"
)

PASS=0; FAIL=0
for cfg in "${CONFIGS[@]}"; do
  IFS='|' read -r tag model steps lr ptflags chaiflags <<< "$cfg"
  [[ -n "${MODEL:-}" && "$MODEL" != "$model" ]] && continue
  DIR=$PDIR/dump_$tag
  echo "############## PARITY: $tag (steps=$steps lr=$lr) ##############"
  $PY $PDIR/parity_pytorch.py --mode dump  --model $model --dir $DIR $ptflags || { echo "dump FAILED"; FAIL=$((FAIL+1)); continue; }
  $PY $PDIR/parity_pytorch.py --mode train --model $model --dir $DIR --steps $steps --lr $lr $ptflags > $DIR/pytorch.loss 2>/dev/null
  bash ${CHAI_ROOT}/chai_run.sh $BIN -sModel=$model -sDir=$DIR -sSteps=$steps -sLr=$lr -sDevice=cpu $chaiflags 2>/dev/null > $DIR/chai.loss
  if $PY $PDIR/compare.py $DIR/chai.loss $DIR/pytorch.loss $TOL; then PASS=$((PASS+1)); else FAIL=$((FAIL+1)); fi
  echo
done
echo "==== PARITY SUMMARY: $PASS passed, $FAIL failed ===="
[[ $FAIL -eq 0 ]]
