#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=01:15:00
#SBATCH --job-name=proto_4gpu
#SBATCH --output=dist_paper/proto/logs/4gpu_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Chapel-driven DDP prototype on 1 node, 1 locale, 4 A100s:
# 0. smoke on 1 GPU; the job stops unless it passes
# 1. parity: MLP (25 MB and 0.05 MB buckets), ViT, GPT against the 1-GPU global-batch reference; ResNet-18 replicas
# 2. race ladder: the issuer polls the legacy signal (legacySignal) with a random delay between the count-down and
#    the event record, at increasing pressure, until a level produces wrong gradients; then the default signal
#    (legacySignal=false) at that level. If no level fails, the test is reported as too weak.
# 3. BatchNorm against PyTorch DDP: ResNet-18, 4 ranks, 200 steps, shared weights and batch stream
#    (benchmarks/pytorch/ddp_bn_parity.py); PyTorch runs twice (run-to-run floor) and with foreach Adam (envelope)
# Every prototype run writes its per-step CSV (CPU placement fields included) with the binary's source hash.
set -uo pipefail
GPUS_PER_NODE=4
source ${CHAI_ROOT}/dist_paper/proto/gasnet_env.sh
cd "$PROTO"
PYTHON=${CHAI_VENV}/bin/python
TORCHRUN=${CHAI_VENV}/bin/torchrun
OUT=$PROTO/results/4gpu_$JOB
mkdir -p "$OUT"
echo "=== proto 4 GPUs, node $HOSTS, job $JOB, $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,name,clocks.max.sm --format=csv,noheader
COMMON="--sourceHash=$BINARY_SOURCE_HASH --jobId=$JOB"

# runPrototype <name> <timeout seconds> <arguments...>: one prototype run, its log and its per-step CSV in $OUT
runPrototype() {
  local name=$1 seconds=$2; shift 2
  timeout -k 15 "$seconds" "$LAUNCH" 1 1 -nl 1 $COMMON --csvOut="$OUT/$name.csv" "$@" > "$OUT/$name.log" 2>&1
  local status=$?
  echo "--- $name exit=$status"
  grep -E "^(ok|FAIL|PROTO|RACE|CHAPEL GPU WORK|      )" "$OUT/$name.log" | head -40
  [ "$status" = 124 ] || [ "$status" = 137 ] && cleanupPrototype
  return $status
}

echo "--- 0. smoke (1 GPU)"
runPrototype smoke 300 --testName=smoke --gpusPerLocale=1
grep -q "PROTO DDP PASSED" "$OUT/smoke.log" || { echo "=== SMOKE FAILED: nothing else run $(date -Iseconds) ==="; exit 1; }

echo "--- 1. parity, 4 ranks, issuer on the host locale"
runPrototype parity 600 --testName=parity --issuerPlacement=host

echo "--- 2. race ladder (300 steps per run, gradients against the reference every step)"
RACE_LEVELS=(
  "--raceDelayMaxMicroseconds=500"
  "--raceDelayMaxMicroseconds=2000 --raceBucketMB=0.25 --raceModelWidth=1024 --raceFeedForward=4096"
  "--raceDelayMaxMicroseconds=5000 --raceBucketMB=0.05 --raceModelWidth=256 --raceFeedForward=1024 --raceLocalBatch=8"
  "--raceDelayMaxMicroseconds=5000 --raceBucketMB=0.25 --raceModelWidth=2048 --raceFeedForward=8192 --raceLayers=2 --raceLocalBatch=32"
)
failingLevel=""
for level in "${!RACE_LEVELS[@]}"; do
  settings=${RACE_LEVELS[$level]}
  echo "race level $((level + 1)): $settings"
  runPrototype "race_legacy_level$((level + 1))" 900 --testName=race --legacySignal=true $settings
  if grep -q "^RACE legacySignal=true.*: FAIL" "$OUT/race_legacy_level$((level + 1)).log"; then
    failingLevel=$((level + 1)); break
  fi
done
if [ -n "$failingLevel" ]; then
  echo "legacy signal produced wrong gradients at level $failingLevel; the fixed signal at the same settings:"
  runPrototype "race_fixed_level$failingLevel" 900 --testName=race --legacySignal=false ${RACE_LEVELS[$((failingLevel - 1))]}
else
  echo "RACE TEST TOO WEAK: the legacy signal produced no wrong gradients at any of ${#RACE_LEVELS[@]} levels"
fi

echo "--- 3. BatchNorm against PyTorch DDP (ResNet-18, 4 ranks, 200 steps)"
BN_DIR=$PROTO/data/bn_resnet18_w4_b32_$JOB
BN_CSV=$OUT/bn_losses.csv
"$PYTHON" "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" --mode dump --model resnet18 --world-size 4 --local-batch 32 \
  --num-batches 50 --dir "$BN_DIR" 2>&1 | tail -2
for run in "pytorch-a forloop" "pytorch-b forloop" "pytorch-foreach foreach"; do
  set -- $run
  timeout -k 15 600 "$TORCHRUN" --standalone --nproc-per-node=4 "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" \
    --mode train --dir "$BN_DIR" --label "$1" --adam-impl "$2" --steps 200 --csv-out "$BN_CSV" > "$OUT/bn_$1.log" 2>&1
  echo "bn $1 exit=$?"; grep -h "BN PARITY RUN" "$OUT/bn_$1.log"
done
runPrototype bnparity 900 --testName=bnparity --bnDir="$BN_DIR" --bnSteps=200 --bnLocalBatch=32 --bnBatches=50 \
  --bnCsvOut="$OUT/bn_chai.csv"
[ -f "$OUT/bn_chai.csv" ] && tail -n +2 "$OUT/bn_chai.csv" >> "$BN_CSV"
"$PYTHON" "$CHAI_ROOT/benchmarks/pytorch/ddp_bn_parity.py" --mode compare --csv-out "$BN_CSV" --reference pytorch-a

echo "=== DONE $(date -Iseconds) ==="
