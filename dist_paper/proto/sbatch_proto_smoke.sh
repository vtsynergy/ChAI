#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --job-name=proto_smoke
#SBATCH --output=dist_paper/proto/logs/smoke_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Chapel-driven DDP prototype on 1 A100, 1 locale:
# 1. smoke: MLP, 2 steps, overlapped backward on the dedicated thread, against the 1-GPU reference; the job
#    stops here unless it prints PROTO DDP PASSED
# 2. issuer-placement check, both variants (issuer on the host locale, issuer inside on here.gpus[0]), 2 MLP
#    steps with --debugGpu=true: Chapel's own GPU kernel launches and copies (GpuDiagnostics) and every device
#    array allocation with its source line, between the PLACEMENT WINDOW markers. The gpu variant may fail;
#    its exit status is recorded.
set -uo pipefail
GPUS_PER_NODE=1
export CHPL_RT_MAX_HEAP_SIZE=8g GASNET_PHYSMEM_MAX=16G
# spike environment, GASNet settings, and the ssh-or-srun spawn probe (the GPUs ssh sees must be this job's)
source ${CHAI_ROOT}/dist_paper/proto/gasnet_env.sh
cd "$PROTO"
echo "=== proto smoke, node $HOSTS, job $JOB, $(date -Iseconds) ==="
SOURCE_HASH_START=$(python3 "${CHAI_ROOT}/benchmarks/harness/source_hash.py")
echo "source_hash $SOURCE_HASH_START, commit $(git -C "${CHAI_ROOT}" rev-parse --short=12 HEAD)"
nvidia-smi --query-gpu=index,name,clocks.max.sm --format=csv,noheader

echo "--- 1. smoke (host placement)"
timeout -k 10 300 "$LAUNCH" 1 1 -nl 1 --testName=smoke --gpusPerLocale=1 > "logs/smoke_host_$JOB.log" 2>&1
echo "exit=$?"
grep -vE "PHYSMEM|ODP|^\s*$" "logs/smoke_host_$JOB.log" | tail -20
grep -q "PROTO DDP PASSED" "logs/smoke_host_$JOB.log" || { echo "=== SMOKE FAILED: placement check not run $(date -Iseconds) ==="; exit 1; }

for placement in host gpu; do
  echo "--- 2. placement check, issuer $placement"
  log="logs/placement_${placement}_$JOB.log"
  timeout -k 10 300 "$LAUNCH" 1 1 -nl 1 --testName=placement --gpusPerLocale=1 --issuerPlacement=$placement \
    --debugGpu=true > "$log" 2>&1
  echo "exit=$?"
  grep -E "^(ok|FAIL|PROTO|CHAPEL GPU WORK|      )" "$log"
  # device array allocations made while the ranks ran, by Chapel source line
  awk '/PLACEMENT WINDOW BEGIN/ {inside = 1} /PLACEMENT WINDOW END/ {inside = 0}
       inside && /chpl_gpu_mem_array_alloc called/ {
         match($0, /file:[^ ]+ line:[0-9]+/); print substr($0, RSTART, RLENGTH) }' "$log" \
    | sort | uniq -c | sort -rn > "logs/placement_${placement}_allocations_$JOB.txt"
  echo "device array allocations inside the window: $(awk '{s += $1} END {print s + 0}' "logs/placement_${placement}_allocations_$JOB.txt") \
at $(wc -l < "logs/placement_${placement}_allocations_$JOB.txt") source lines (logs/placement_${placement}_allocations_$JOB.txt)"
  head -15 "logs/placement_${placement}_allocations_$JOB.txt"
  grep -m5 -E "Segmentation|signal|error|halt" "$log"
done
[ "$(python3 "${CHAI_ROOT}/benchmarks/harness/source_hash.py")" = "$SOURCE_HASH_START" ] || echo "WARNING: sources changed during this job (source_hash at start $SOURCE_HASH_START)"
echo "=== DONE $(date -Iseconds) ==="
