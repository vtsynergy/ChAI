#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
: "${CHAI_SCRATCH:?set CHAI_SCRATCH to a scratch directory for large files}"
# Validation of the multi-node launcher. Started by sbatch_launch_smoke_2node.sh (2 exclusive nodes) and
# sbatch_launch_precheck_2node.sh (2 shared nodes, SMOKE_ variables). Nothing here is a reported timing.
#   0. every binary is newer than its sources (binary_check.py); the job stops here if not
#   1. nodes: ssh sees the job's GPUs and cores on each node, no GPU process before the first run
#   2. gradient parity at 16 GPUs, 1e-4, for the engines c10d, native and Chapel-driven DDP (gradient_parity.py);
#      the job stops here if any fails
#   3. loss parity: the 4 setups (and PyTorch's own floor) x 3 models at 16 GPUs, 10 steps from the same weights
#      (loss_parity.py), then 5 measured steps. Runs twice: with every option as set (reported, expected to fail),
#      and as test A (ChAI without fused ops, PyTorch with ChAI's linear layer), which must pass.
#      ResNet-50 with ChAI's own engine and with Chapel-driven DDP is judged by test C (average_check.py) instead.
#   4. rows: every field of every row (smoke_check.py): TF32 flags, binding, threads, telemetry from both nodes;
#      also at 1 GPU for each setup, and in CUDA-graphs mode at 16 GPUs for the 3 setups that have it; nodes exclusive
#   5. NCCL transport at 16 GPUs: InfiniBand, and which adapter each GPU uses
#   6. a run that exceeds its limit leaves no process on either node
# Checks 3 to 6 all run even if one of them fails. Verdicts go to results/<experiment>_checks.csv; in its cause
# column, shared_nodes marks a check that failed because the nodes are shared, which is not a bug.
set -uo pipefail
ROOT=${CHAI_ROOT}
HARNESS=$ROOT/benchmarks/harness
PYTHON=${CHAI_VENV}/bin/python
JOB=$SLURM_JOB_ID
EXPERIMENT=${SMOKE_EXPERIMENT:-launch_smoke_a100_2node}
GPUS_PER_NODE=${SMOKE_GPUS_PER_NODE:-8}
CORES_PER_GPU=${SMOKE_CORES_PER_GPU:-16}
SHARED=${SMOKE_SHARED:-0}
GPUS=$((2 * GPUS_PER_NODE))
RESULTS=$HARNESS/results
OUT=$RESULTS/$EXPERIMENT
CHECKS=$RESULTS/${EXPERIMENT}_checks.csv
WEIGHTS=${CHAI_SCRATCH}/chai_loss_parity/$EXPERIMENT
source "$HARNESS/env_a100.sh"
cd "$ROOT"
HOSTS=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
SOURCE_HASH=$(python3 "$HARNESS/source_hash.py")
mkdir -p "$OUT"
echo "=== launch smoke, $GPUS GPUs, nodes ${HOSTS[*]}, job $JOB, $(date -Iseconds) ==="
echo "source_hash $SOURCE_HASH, commit $(git rev-parse --short=12 HEAD), Chapel-driven programs built from $(cat dist_paper/proto/build/bench_chapel_ddp.provenance dist_paper/proto/build/proto_ddp_parity.provenance | tr '\n' ' ')"
[ -e "$CHECKS" ] || echo "job_id,check,passed,cause,detail,source_hash" > "$CHECKS"
failed=0
failedShared=0
# check <name> <exit status> <detail> [shared]: with shared, a failure on shared nodes is counted apart
check() {
  local passed=0 cause="" verdict=PASSED
  if [ "$2" = 0 ]; then passed=1
  elif [ "${4:-}" = shared ] && [ "$SHARED" = 1 ]; then cause=shared_nodes; verdict="NOT MET, NODES ARE SHARED"; failedShared=$((failedShared + 1))
  else cause=failure; verdict=FAILED; failed=$((failed + 1)); fi
  echo "$JOB,$1,$passed,$cause,\"$3\",$SOURCE_HASH" >> "$CHECKS"
  echo "CHECK $1 $verdict: $3"
}

# order index: unique per run of an experiment (also the port)
INDEX=0
# launch <experiment suffix> <preset> <gpus> <setup> [run_one arguments...]
launch() {
  local suffix=$1 preset=$2 gpus=$3 setup=$4; shift 4
  local setting nodes=$((gpus > GPUS_PER_NODE ? 2 : 1))
  case $setup in
    pytorch-ddp-eager) setting="--program pytorch --engine ddp --launcher srun-torchrun --mode eager --option adam_mode=fused" ;;
    pytorch-ddp-eager-foreach) setting="--program pytorch --engine ddp --launcher srun-torchrun --mode eager --option adam_mode=default" ;;
    pytorch-ddp-graphs) setting="--program pytorch --engine ddp --launcher srun-torchrun --mode graphs --option adam_mode=fused" ;;
    chai-c10d-eager) setting="--program chai --engine c10d --launcher srun-torchrun --mode eager --option adam_mode=fused --option fuse_ops=1" ;;
    chai-c10d-graphs) setting="--program chai --engine c10d --launcher srun-torchrun --mode graphs --option adam_mode=fused --option fuse_ops=1" ;;
    chai-native-eager) setting="--program chai --engine native --launcher srun-torchrun --mode eager --option adam_mode=fused --option fuse_ops=1" ;;
    chai-native-graphs) setting="--program chai --engine native --launcher srun-torchrun --mode graphs --option adam_mode=fused --option fuse_ops=1" ;;
    chai-chapel-eager) setting="--program chai --engine chapel --launcher chapel-multilocale --mode eager --option adam_mode=fused --option fuse_ops=1" ;;
    pytorch-ddp-plain) setting="--program pytorch --engine ddp --launcher srun-torchrun --mode eager --option adam_mode=fused --option matmul_linear=1" ;;
    pytorch-ddp-plain-foreach) setting="--program pytorch --engine ddp --launcher srun-torchrun --mode eager --option adam_mode=default --option matmul_linear=1" ;;
    chai-c10d-plain) setting="--program chai --engine c10d --launcher srun-torchrun --mode eager --option adam_mode=fused --option fuse_ops=0" ;;
    chai-native-plain) setting="--program chai --engine native --launcher srun-torchrun --mode eager --option adam_mode=fused --option fuse_ops=0" ;;
    chai-chapel-plain) setting="--program chai --engine chapel --launcher chapel-multilocale --mode eager --option adam_mode=fused --option fuse_ops=0" ;;
    *) echo "unknown setup $setup"; return 2 ;;
  esac
  INDEX=$((INDEX + 1))
  "$PYTHON" "$HARNESS/run_one.py" --experiment "$EXPERIMENT$suffix" --repetition 0 --order-index $INDEX \
    --configuration "$setup" --preset "$preset" --gpus "$gpus" --nodes "$nodes" --cores-per-gpu "$CORES_PER_GPU" $setting \
    --option channels_last=1 --warmup 11 --iters 5 --seed 0 --timeout 300 "$@"
}

echo "--- 0. binaries and sources"
python3 "$HARNESS/binary_check.py"
binaryStatus=$?
check binaries_up_to_date $binaryStatus "every binary newer than its sources and their last commit (job output)"
[ $binaryStatus = 0 ] || { echo "=== A BINARY IS NOT UP TO DATE: nothing else was run $(date -Iseconds) ==="; exit 1; }
uncommitted=$(python3 "$HARNESS/source_hash.py" --list | tr '\n' '\0' | xargs -0 git --no-optional-locks status --porcelain -- 2>&1)
[ -z "$uncommitted" ]
check sources_committed $? "no hashed source differs from commit $(git rev-parse --short=12 HEAD)"
[ -z "$uncommitted" ] || echo "$uncommitted"

echo "--- 1. nodes"
# the GPUs and cores a process may use, on one line: over ssh (how Chapel's launcher starts locales) and in a Slurm step
VIEW='nvidia-smi -L | grep -oE "GPU-[0-9a-f-]+" | sort | tr "\n" " "; taskset -cp $$ | sed "s/.*: /cores /"'
for host in "${HOSTS[@]}"; do
  overSsh=$(timeout 60 ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$host" "$VIEW" 2>/dev/null | tail -1)
  inStep=$(srun --overlap --nodes=1 --ntasks=1 --nodelist="$host" --cpus-per-task="$SLURM_CPUS_ON_NODE" --cpu-bind=none bash -c "$VIEW" 2>/dev/null | tail -1)
  gpus=$(grep -o "GPU-" <<< "$overSsh" | wc -l)
  [ "$gpus" = "$GPUS_PER_NODE" ] && [ "$overSsh" = "$inStep" ]
  sshStatus=$?
  # no answer at all is a failure, also on shared nodes
  kind=shared
  [ "$gpus" -gt 0 ] && [ -n "$inStep" ] || kind=""
  check "ssh_view_$host" $sshStatus "$gpus GPUs over ssh, $GPUS_PER_NODE expected; the same GPUs and cores as in a Slurm step (cores ${inStep##* })" $kind
  [ $sshStatus = 0 ] || printf 'over ssh: %s\nin a step: %s\n' "$overSsh" "$inStep"
  # on shared nodes, a locale started over ssh could then use other people's GPUs or cores
  [ $sshStatus = 0 ] || [ "$SHARED" = 0 ] || { echo "=== SSH IS NOT CONFINED TO THE JOB: nothing else was run $(date -Iseconds) ==="; exit 1; }
done
srun --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none python3 "$HARNESS/node_probe.py" > "$OUT/probe_start_$JOB.log" 2>&1
# node_probe.py marks each GPU process as mine, other or unknown; only other users' processes come from sharing
kind=shared
[ "$(grep -c ':other"' "$OUT/probe_start_$JOB.log")" -gt 0 ] && ! grep -qE ':(mine|unknown)"' "$OUT/probe_start_$JOB.log" || kind=""
[ "$(grep -c '"gpu_processes": \[\]' "$OUT/probe_start_$JOB.log")" = 2 ]
check gpus_idle_at_start $? "no GPU process on either node (probe_start_$JOB.log)" $kind

echo "--- 2. gradient parity at $GPUS GPUs"
"$PYTHON" "$HARNESS/gradient_parity.py" --experiment $EXPERIMENT --nodes 2 --gpus $GPUS --cores-per-gpu "$CORES_PER_GPU" --timeout 240
gradientStatus=$?
check gradient_parity $gradientStatus "3 engines x 2 option sets, $GPUS GPUs, tolerance 1e-4 (${EXPERIMENT}_gradient.csv)"
[ $gradientStatus = 0 ] || { echo "=== GRADIENT PARITY FAILED: nothing else was run $(date -Iseconds) ==="; exit 1; }

echo "--- 3. loss parity at $GPUS GPUs"
"$PYTHON" "$HARNESS/loss_parity.py" dump --directory "$WEIGHTS" --presets resnet50 gpt85m bertbase
check loss_parity_dump $? "shared initial weights in $WEIGHTS"
for preset in resnet50 gpt85m bertbase; do
  for setup in pytorch-ddp-eager pytorch-ddp-eager-foreach chai-c10d-eager chai-native-eager chai-chapel-eager; do
    launch _parity $preset $GPUS $setup --loss-parity "$WEIGHTS/$preset"
  done
done
"$PYTHON" "$HARNESS/loss_parity.py" compare "$RESULTS/${EXPERIMENT}_parity.csv" --job "$JOB" --expected 15 \
  --out "$RESULTS/${EXPERIMENT}_parity_result.csv"
check loss_parity $? "first 10 losses of the 4 setups, 3 models, $GPUS GPUs (${EXPERIMENT}_parity_result_summary.csv)"
for preset in resnet50 gpt85m bertbase; do
  for setup in pytorch-ddp-plain pytorch-ddp-plain-foreach chai-c10d-plain chai-native-plain chai-chapel-plain; do
    launch _parity_plain $preset $GPUS $setup --loss-parity "$WEIGHTS/$preset"
  done
done
"$PYTHON" "$HARNESS/loss_parity.py" compare "$RESULTS/${EXPERIMENT}_parity_plain.csv" --job "$JOB" --expected 15 \
  --reference pytorch-ddp-plain --floor pytorch-ddp-plain-foreach --average-check \
  --out "$RESULTS/${EXPERIMENT}_parity_plain_result.csv"
check loss_parity_plain $? "test A: the same without ChAI's fused ops, same linear layer on both sides; ResNet-50 with the engines native and chapel is judged by test C (${EXPERIMENT}_parity_plain_result_summary.csv)"
"$PYTHON" "$HARNESS/average_check.py" "$RESULTS/${EXPERIMENT}_parity_plain.csv" --job "$JOB" --experiment "$EXPERIMENT" \
  --weights "$WEIGHTS/resnet50" --engines native chapel --nodes 2 --gpus $GPUS --cores-per-gpu "$CORES_PER_GPU"
check engine_average $? "test C: ResNet-50 gradient averages right to rounding, losses of the engines native and chapel the same (${EXPERIMENT}_average.csv)"

echo "--- 4. rows"
"$PYTHON" "$HARNESS/smoke_check.py" "$RESULTS/${EXPERIMENT}_parity.csv" --job "$JOB" --expected 15 --iters 5
check rows_${GPUS}_gpus $? "15 rows, every field (${EXPERIMENT}_parity.csv)"
for setup in pytorch-ddp-eager chai-c10d-eager chai-native-eager chai-chapel-eager; do launch "" resnet50 1 $setup; done
for setup in pytorch-ddp-graphs chai-c10d-graphs chai-native-graphs; do launch "" resnet50 $GPUS $setup; done

echo "--- 5. NCCL transport at $GPUS GPUs"
for setup in pytorch-ddp-eager chai-chapel-eager; do
  launch "" resnet50 $GPUS $setup --env NCCL_DEBUG=INFO --env NCCL_DEBUG_SUBSYS=INIT,NET
  log=$(ls "$OUT/${JOB}_$(printf %03d $INDEX)_"*.log)
  echo "adapters found:"; grep -hoE "NET/(IB|Socket) : Using .*" "$log" | sort | uniq -c
  echo "channels between nodes:"; grep -hoE "via NET/[A-Za-z]+/[0-9]+(/[A-Za-z]+)?" "$log" | sort | uniq -c
  grep -qE "via NET/IB" "$log" && ! grep -qE "via NET/Socket" "$log"
  check "nccl_infiniband_$setup" $? "every channel between nodes over InfiniBand ($(basename "$log"))"
done
"$PYTHON" "$HARNESS/smoke_check.py" "$RESULTS/$EXPERIMENT.csv" --job "$JOB" --expected 9 --iters 5
check rows_1_gpu_graphs_debug $? "9 rows, every field ($EXPERIMENT.csv)"
"$PYTHON" -c '
import sys
sys.path.insert(0, sys.argv[1])
from harness_common import read_rows
values = [row["exclusive"] for path in sys.argv[3:] for _, row in read_rows(path) if row["job_id"] == sys.argv[2]]
print("exclusive column:", {value: values.count(value) for value in sorted(set(values))})
sys.exit(0 if values and set(values) == {"1"} else 1)
' "$HARNESS" "$JOB" "$RESULTS/${EXPERIMENT}_parity.csv" "$RESULTS/$EXPERIMENT.csv"
check rows_exclusive $? "exclusive is 1 in every row, as the scaling tables require" shared

echo "--- 6. runs that exceed their limit"
for setup in pytorch-ddp-eager chai-native-eager chai-chapel-eager; do
  launch _timeout resnet50 $GPUS $setup --iters 100000 --timeout 90
  srun --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none bash -c \
    'echo "LEFT $(hostname -s): $(pgrep -u $USER -fc "[b]ench_models_ddp|[b]ench_chapel_ddp_real")"' > "$OUT/left_${setup}_$JOB.log" 2>&1
  cat "$OUT/left_${setup}_$JOB.log"
  tail -1 "$RESULTS/${EXPERIMENT}_timeout.csv" | "$PYTHON" -c '
import csv, sys
sys.path.insert(0, sys.argv[1])
from harness_common import ALL_COLUMNS
row = dict(zip(ALL_COLUMNS, next(csv.reader(sys.stdin))))
print("status", row["status"], "GPU processes after", row["gpu_processes_after"], "wall", row["wall_seconds"])
sys.exit(0 if (row["job_id"], row["configuration"], row["status"], row["gpu_processes_after"]) == (sys.argv[2], sys.argv[3], "timeout", "0") else 1)
' "$HARNESS" "$JOB" $setup
  rowStatus=$?
  [ $rowStatus = 0 ] && [ "$(grep -c '^LEFT .*: 0$' "$OUT/left_${setup}_$JOB.log")" = 2 ]
  check "timeout_$setup" $? "stopped at 90 s, no process left on either node (${EXPERIMENT}_timeout.csv, left_${setup}_$JOB.log)"
done

[ "$(python3 "$HARNESS/source_hash.py")" = "$SOURCE_HASH" ] || echo "WARNING: sources changed during this job (source_hash at start $SOURCE_HASH)"
echo "=== DONE $(date -Iseconds): $failed checks failed, $failedShared more not met because the nodes are shared ==="
grep "^$JOB," "$CHECKS"
exit $((failed > 0))
