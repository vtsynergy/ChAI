#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --job-name=proto_2node
#SBATCH --output=dist_paper/proto/logs/2node_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Chapel-driven DDP prototype across 2 nodes: one locale per node, one rank per GPU, 8 ranks; the NCCL id is
# created on locale 0 and moved by Chapel. Smoke on 1 GPU first (the job stops unless it passes), then the parity
# test: MLP (25 MB and 0.05 MB buckets), ViT, GPT against the 1-GPU global-batch reference, ResNet-18 replicas
# bit-identical, every bucket issued once per step. Writes per-step CSVs with the CPU placement fields.
set -uo pipefail
GPUS_PER_NODE=4
source ${CHAI_ROOT}/dist_paper/proto/gasnet_env.sh
cd "$PROTO"
OUT=$PROTO/results/2node_$JOB
mkdir -p "$OUT"
echo "=== proto 2 nodes, nodes $HOSTS, job $JOB, $(date -Iseconds) ==="
nvidia-smi --query-gpu=index,name --format=csv,noheader
COMMON="--sourceHash=$BINARY_SOURCE_HASH --jobId=$JOB"

echo "--- 0. smoke (1 locale, 1 GPU)"
timeout -k 15 300 "$LAUNCH" 1 1 -nl 1 $COMMON --csvOut="$OUT/smoke.csv" --testName=smoke --gpusPerLocale=1 \
  > "$OUT/smoke.log" 2>&1
echo "exit=$?"; grep -E "^(ok|FAIL|PROTO|      )" "$OUT/smoke.log"
grep -q "PROTO DDP PASSED" "$OUT/smoke.log" || { cleanupPrototype; echo "=== SMOKE FAILED: parity not run ==="; exit 1; }

echo "--- 1. parity, 2 locales x 4 GPUs, issuer on the host locale"
timeout -k 15 900 "$LAUNCH" 2 2 -nl 2 $COMMON --csvOut="$OUT/parity.csv" --testName=parity --issuerPlacement=host \
  > "$OUT/parity.log" 2>&1
status=$?
echo "exit=$status"; grep -E "^(===|ok|FAIL|PROTO|CHAPEL GPU WORK|      )" "$OUT/parity.log"
[ "$status" = 0 ] || cleanupPrototype
echo "=== DONE $(date -Iseconds) ==="
