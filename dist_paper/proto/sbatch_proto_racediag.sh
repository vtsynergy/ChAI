#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --job-name=proto_racediag
#SBATCH --output=dist_paper/proto/logs/racediag_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Race diagnosis: the GPT race model at the level-1 settings of the 4-GPU race ladder, seed 0, 300 steps.
# Needs a binary with the --seed option.
#   A0, A0b  default signal, no delay (twice)
#   A1, A2   default signal, random delay of 0 to 500 microseconds (twice)
#   L1       legacy signal, random delay of 0 to 500 microseconds
#   W0, W1   one rank, local batch 64 (the 4-rank global batch), no delay and 0 to 500 microseconds
# The default signal passes if A0b, A1 and A2 equal A0 in every rank-step and L1 does not (compare_proto_steps.py).
# Then BatchNorm run-to-run floors on the batches saved by job 9102843 (BN_DIR): one more PyTorch run and two
# more ChAI runs, appended to that job's bn_losses.csv.
set -uo pipefail
GPUS_PER_NODE=4
source ${CHAI_ROOT}/dist_paper/proto/gasnet_env.sh
cd "$PROTO"
PYTHON=${CHAI_VENV}/bin/python
TORCHRUN=${CHAI_VENV}/bin/torchrun
OUT=$PROTO/results/racediag_$JOB
mkdir -p "$OUT"
echo "=== proto race diagnosis, node $HOSTS, job $JOB, $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,name,clocks.max.sm --format=csv,noheader
COMMON="--sourceHash=$BINARY_SOURCE_HASH --jobId=$JOB --seed=0"

# runPrototype <name> <timeout seconds> <arguments...>: one prototype run, its log and its per-step CSV in $OUT
runPrototype() {
  local name=$1 seconds=$2; shift 2
  timeout -k 15 "$seconds" "$LAUNCH" 1 1 -nl 1 $COMMON --csvOut="$OUT/$name.csv" "$@" > "$OUT/$name.log" 2>&1
  local status=$?
  echo "--- $name exit=$status"
  grep -E "^(ok|FAIL|PROTO|RACE|CHAPEL GPU WORK|      )" "$OUT/$name.log" | head -20
  [ "$status" = 124 ] || [ "$status" = 137 ] && cleanupPrototype
  return $status
}

echo "--- 0. smoke (1 GPU)"
runPrototype smoke 300 --testName=smoke --gpusPerLocale=1
grep -q "PROTO DDP PASSED" "$OUT/smoke.log" || { echo "=== SMOKE FAILED: nothing else run $(date -Iseconds) ==="; exit 1; }

echo "--- 1. race runs (exit 1 is expected while the 1e-4 reference check fails; the verdict is the comparison)"
RACE="--testName=race --raceSteps=300"
runPrototype race_A0 900 $RACE --legacySignal=false --raceDelayMaxMicroseconds=0
runPrototype race_A0b 900 $RACE --legacySignal=false --raceDelayMaxMicroseconds=0
runPrototype race_A1 900 $RACE --legacySignal=false --raceDelayMaxMicroseconds=500
runPrototype race_A2 900 $RACE --legacySignal=false --raceDelayMaxMicroseconds=500
runPrototype race_L1 900 $RACE --legacySignal=true --raceDelayMaxMicroseconds=500
runPrototype race_W0 900 $RACE --gpusPerLocale=1 --raceLocalBatch=64 --legacySignal=false --raceDelayMaxMicroseconds=0
runPrototype race_W1 900 $RACE --gpusPerLocale=1 --raceLocalBatch=64 --legacySignal=false --raceDelayMaxMicroseconds=500

echo "--- 2. comparisons"
"$PYTHON" summarize_proto.py "$OUT"/smoke.csv "$OUT"/race_*.csv --summary-out "$OUT/summary.csv"
for pair in "race_A0b race_A0" "race_A1 race_A0" "race_A2 race_A0" "race_L1 race_A0" "race_W1 race_W0"; do
  set -- $pair
  "$PYTHON" compare_proto_steps.py "$OUT/$2.csv" "$OUT/$1.csv" --check "GPT race" --summary-out "$OUT/same_${1}.csv"
done

echo "--- 3. BatchNorm run-to-run floors (ResNet-18, 4 ranks, 200 steps, saved batches)"
BN_DIR=$PROTO/data/bn_resnet18_w4_b32_9102843
BN_CSV=$OUT/bn_losses.csv
cp "$PROTO/results/4gpu_9102843/bn_losses.csv" "$BN_CSV"
timeout -k 15 600 "$TORCHRUN" --standalone --nproc-per-node=4 "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" \
  --mode train --dir "$BN_DIR" --label pytorch-c --adam-impl forloop --steps 200 --csv-out "$BN_CSV" > "$OUT/bn_pytorch-c.log" 2>&1
echo "bn pytorch-c exit=$?"; grep -h "BN PARITY RUN" "$OUT/bn_pytorch-c.log"
for run in chai-b chai-c; do
  runPrototype "bnparity_$run" 900 --testName=bnparity --bnDir="$BN_DIR" --bnSteps=200 --bnLocalBatch=32 --bnBatches=50 \
    --bnCsvOut="$OUT/bn_$run.csv"
  [ -f "$OUT/bn_$run.csv" ] && tail -n +2 "$OUT/bn_$run.csv" | sed "s/^chai,/$run,/" >> "$BN_CSV"
done
"$PYTHON" "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" --mode compare --csv-out "$BN_CSV" --reference pytorch-a \
  --summary-out "$OUT/bn_summary.csv"
"$PYTHON" "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" --mode compare --csv-out "$BN_CSV" --reference chai \
  --summary-out "$OUT/bn_summary_vs_chai.csv"

echo "=== DONE $(date -Iseconds) ==="
