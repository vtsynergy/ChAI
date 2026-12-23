#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
#
# One campaign job: trains MODEL with FRAMEWORK (chai|pytorch) on real data, with the
# same config and matched per-tensor Adam on both sides. Logs steady-state throughput
# and loss, checkpoints, and resumes from the last checkpoint. Submitted by
# submit_campaign.sh.
# Env: MODEL, FRAMEWORK, ARCH, MAXSEC, MAXSTEPS, CKDIR.
set -uo pipefail
ROOT=${CHAI_ROOT}
DATA=$ROOT/benchmarks/data
PY=${CHAI_VENV}/bin/python
MODEL="${MODEL:?}"; FRAMEWORK="${FRAMEWORK:?}"; ARCH="${ARCH:-a100}"
MAXSEC="${MAXSEC:-3600}"; MAXSTEPS="${MAXSTEPS:-500000}"
CKDIR="${CKDIR:-$ROOT/benchmarks/results_campaign/$ARCH/ckpt}"
mkdir -p "$CKDIR"
CK="$CKDIR/${MODEL}_${FRAMEWORK}"

module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export TORCH_CPP_LOG_LEVEL=ERROR
echo "==== $MODEL/$FRAMEWORK on $ARCH | $(date -Iseconds) ===="
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1

# Per-model config, the same for both frameworks
case "$MODEL" in
  gpt)      CHAI="-sModel=gpt -sBatch=24 -sSeqLen=512 -sDModel=768 -sNHead=12 -sNumLayers=12 -sDimFf=3072"
            PT="--model gpt --batch 24 --seq 512 --emb-dim 768 --n-head 12 --num-layers 12 --dim-ff 3072" ;;
  lstm)     CHAI="-sModel=lstm -sBatch=64 -sSeqLen=256 -sDModel=512 -sHidden=1024 -sNumLayers=2"
            PT="--model lstm --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2" ;;
  gru)      CHAI="-sModel=gru -sBatch=64 -sSeqLen=256 -sDModel=512 -sHidden=1024 -sNumLayers=2"
            PT="--model gru --batch 64 --seq 256 --emb-dim 512 --hidden 1024 --num-layers 2" ;;
  resnet50) CHAI="-sModel=resnet50 -sBatch=128"
            PT="--model resnet50 --batch 128" ;;
  alexnet)  CHAI="-sModel=alexnet -sBatch=128 -sAlexResize=224 -sAlexPool=6"
            PT="--model alexnet --batch 128 --alex-resize 224 --alex-pool 6" ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac

# On USR1 (120 s before the time limit): drop a sentinel so the trainer checkpoints
# and exits, then requeue.
trap 'touch "$CK.requeue"; sleep 110; scontrol requeue "$SLURM_JOB_ID" 2>/dev/null' USR1

if [[ "$FRAMEWORK" == "chai" ]]; then
  [[ -x "$ROOT/build/train_resumable" ]] || bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/train_resumable.chpl" train_resumable >/dev/null 2>&1
  RESUME=""; [[ -f "$CK.params" ]] && RESUME="-sResumeFrom=$CK"
  # stderr -> .err so the cuDNN RNN "weights not contiguous" warning (emitted
  # every step for LSTM/GRU) does not flood the throughput log or slow the run.
  bash "${CHAI_ROOT}/chai_run.sh" "$ROOT/build/train_resumable" \
      -sModel=$MODEL -sDataDir=$DATA -sCheckpointPath=$CK $RESUME \
      -sMaxSeconds=$MAXSEC -sMaxSteps=$MAXSTEPS -sCheckpointEvery=2000 -sLogEvery=200 -sLr=3e-4 $CHAI 2>"$CK.err" &
  wait
else
  RESUME=""; [[ -f "$CK.pt" ]] && RESUME="--resume $CK"
  $PY "$ROOT/benchmarks/pytorch/train_long.py" \
      --data-dir $DATA --ckpt $CK $RESUME \
      --max-seconds $MAXSEC --max-steps $MAXSTEPS --ckpt-every 2000 --log-every 200 --lr 3e-4 $PT 2>"$CK.err" &
  wait
fi

# Count [done] markers in $CK.donelog. Requeueing happens only through the USR1 trap.
DONE=$(grep -c "\[done\]" "$CK.donelog" 2>/dev/null || true)
echo "==== segment done $(date -Iseconds) ===="
