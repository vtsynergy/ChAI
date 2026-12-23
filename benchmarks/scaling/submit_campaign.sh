#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Submits the real-training campaign: one sbatch_campaign.sh job per (model,
# framework) on the normal_q partition of each GPU type in ARCHES. Results and
# checkpoints go to benchmarks/results_campaign/<TAG><arch>/. Env:
#   MODELS, FRAMEWORKS, ARCHES, MAXSEC, MAXSTEPS, TIME, TAG
set -uo pipefail
ROOT=${CHAI_ROOT}
MODELS="${MODELS:-gpt lstm gru resnet50 alexnet}"
FRAMEWORKS="${FRAMEWORKS:-chai pytorch}"
ARCHES="${ARCHES:-a100 h200}"
MAXSEC="${MAXSEC:-3600}"
MAXSTEPS="${MAXSTEPS:-500000}"
TIME="${TIME:-01:30:00}"
TAG="${TAG:-}"

for arch in $ARCHES; do
  part="${arch}_normal_q"; gres="gpu:${arch}:1"
  outdir="$ROOT/benchmarks/results_campaign/${TAG}${arch}"
  ckdir="$outdir/ckpt"; mkdir -p "$ckdir"
  for model in $MODELS; do
    for fw in $FRAMEWORKS; do
      sbatch --partition="$part" --gres="$gres" --time="$TIME" \
        --job-name="c_${model}_${fw}_${arch}" \
        --output="$outdir/${model}_${fw}.out" \
        --export=ALL,MODEL=$model,FRAMEWORK=$fw,ARCH=$arch,MAXSEC=$MAXSEC,MAXSTEPS=$MAXSTEPS,CKDIR=$ckdir \
        "$ROOT/benchmarks/scaling/sbatch_campaign.sh"
    done
  done
done
echo "submitted. queue:"
squeue -u "$(whoami)" -o "%.10i %.26j %.16P %.2t %R" | head -50
