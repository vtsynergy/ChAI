#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Training-curve parity driver. For each model PyTorch dumps shared seed-0
# weights and a fixed stream of NB batches. PyTorch and ChAI then each train STEPS
# steps from those weights, cycling the same batch order, for every
# (device, optimiser) config. Each config runs twice to show the run-to-run noise.
# Output: tcparity/results/<model>_<dev>_<opt>_run<r>_{pt,chai}.loss
set -uo pipefail
ROOT=${CHAI_ROOT}
PY=${CHAI_VENV}/bin/python
TC=$ROOT/benchmarks/tcparity
BIN=$ROOT/build/tcparity_train
OUT=$TC/results; mkdir -p "$OUT"

STEPS=${STEPS:-3000}
MODELS=${MODELS:-"gpt alexnet"}
# device:optimiser configs. cuda:adam is the main one; the others localize a difference.
DEVOPTS=${DEVOPTS:-"cuda:adam cuda:sgd cpu:adam"}
NB=${NB:-64}
RUNS=${RUNS:-"1 2"}

declare -A PTD CHD ALR SLR
PTD[gpt]="--batch 8 --seq 32 --vocab 128 --emb-dim 128 --n-head 4 --num-layers 2 --dim-ff 256 --max-len 64"
CHD[gpt]="-sBatch=8 -sSeqLen=32 -sVocab=128 -sEmbDim=128 -sNHead=4 -sNumLayers=2 -sDimFf=256 -sMaxLen=64"
ALR[gpt]=0.001; SLR[gpt]=0.5
PTD[alexnet]="--batch 8 --img-h 64 --img-w 64 --alex-pool 1 --num-classes 10"
CHD[alexnet]="-sBatch=8 -sImgH=64 -sImgW=64 -sAlexPool=1 -sNumClasses=10"
ALR[alexnet]=0.001; SLR[alexnet]=0.05

[[ -x "$BIN" ]] || { echo "missing $BIN, build first"; exit 1; }

for model in $MODELS; do
  DIR=$OUT/dump_$model
  echo "==== dump $model ($NB batches) ===="
  $PY "$TC/tcparity_pytorch.py" --mode dump --model "$model" --dir "$DIR" --num-batches "$NB" ${PTD[$model]} || { echo "dump FAILED $model"; continue; }
  for devopt in $DEVOPTS; do
    dev=${devopt%%:*}; opt=${devopt##*:}
    lr=${ALR[$model]}; [[ "$opt" == sgd ]] && lr=${SLR[$model]}
    chdev=gpu; [[ "$dev" == cpu ]] && chdev=cpu
    for run in $RUNS; do
      tag=${model}_${dev}_${opt}_run${run}
      echo "---- $tag : pytorch ----"
      $PY "$TC/tcparity_pytorch.py" --mode train --model "$model" --dir "$DIR" \
          --steps "$STEPS" --lr "$lr" --opt "$opt" --device "$dev" --run-id "$run" \
          ${PTD[$model]} > "$OUT/${tag}_pt.loss" 2>/dev/null || echo "  pt run failed"
      echo "---- $tag : chai ----"
      bash "${CHAI_ROOT}/chai_run.sh" "$BIN" -sModel="$model" -sDir="$DIR" -sSteps="$STEPS" \
          -sLr="$lr" -sOpt="$opt" -sDevice="$chdev" -sNumBatches="$NB" \
          ${CHD[$model]} 2>/dev/null > "$OUT/${tag}_chai.loss" || echo "  chai run failed"
      cp=$(wc -l < "$OUT/${tag}_pt.loss" 2>/dev/null); cc=$(wc -l < "$OUT/${tag}_chai.loss" 2>/dev/null)
      echo "     pt=$cp lines, chai=$cc lines"
    done
  done
done
echo "==== tcparity runs done $(date -Iseconds) ===="
