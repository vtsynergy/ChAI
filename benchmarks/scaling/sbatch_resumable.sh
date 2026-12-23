#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
#
# Resumable GPT char-LM training on TinyShakespeare that survives Slurm time limits
# and preemption through checkpoint and requeue:
#   1. The trainer checkpoints and exits after MAXSEC seconds (less than --time);
#      this script then requeues the job if MAXSTEPS is not reached.
#   2. A USR1 trap (120 s before the time limit) drops a sentinel so the trainer
#      checkpoints and exits, then requeues. This covers preemption.
# Submit:
#   sbatch --partition=a100_preemptable_q --gres=gpu:a100:1 \
#          --output=benchmarks/results_long/tinyshakespeare.out \
#          benchmarks/scaling/sbatch_resumable.sh
# Re-running the same command, or a requeue, resumes from the latest checkpoint.
# Env: CK (checkpoint path prefix), MAXSEC (1500), MAXSTEPS (200000).
set -uo pipefail
ROOT=${CHAI_ROOT}
CK="${CK:-$ROOT/benchmarks/results_long/tinyshakespeare_gpt}"
MAXSEC="${MAXSEC:-1500}"      # trainer wall-time budget per job, less than the Slurm --time
MAXSTEPS="${MAXSTEPS:-200000}"
mkdir -p "$(dirname "$CK")"

trap 'echo "[trap] USR1 -> sentinel + requeue"; touch "$CK.requeue"; sleep 110; scontrol requeue "$SLURM_JOB_ID" 2>/dev/null' USR1

# Resume automatically if a checkpoint exists.
RESUME=""
[[ -f "$CK.params" ]] && RESUME="-sResumeFrom=$CK"
echo "==== resumable train | $(date -Iseconds) | resume='${RESUME}' ===="
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1

bash "${CHAI_ROOT}/chai_run.sh" "$ROOT/build/train_resumable" \
    -sDataDir="$ROOT/benchmarks/data" -sCheckpointPath="$CK" $RESUME \
    -sMaxSeconds="$MAXSEC" -sMaxSteps="$MAXSTEPS" \
    -sCheckpointEvery=1000 -sLogEvery=200 \
    -sBatch=32 -sSeqLen=128 -sDModel=256 -sNHead=8 -sNumLayers=4 -sDimFf=1024 -sLr=3e-4 &
wait

# If the trainer stopped on the time budget rather than MAXSTEPS, requeue to continue.
STEP=$(cat "$CK.meta" 2>/dev/null || echo 0)
if [[ "$STEP" -lt "$MAXSTEPS" ]]; then
    echo "[requeue] step $STEP < $MAXSTEPS, requeueing to continue"
    scontrol requeue "$SLURM_JOB_ID" 2>/dev/null || echo "(manual resubmit needed)"
else
    echo "[done] reached step $STEP >= $MAXSTEPS"
fi
echo "==== job segment done $(date -Iseconds) ===="
