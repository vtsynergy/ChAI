#!/bin/bash
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=h_build
#SBATCH --output=benchmarks/harness/results/build_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Rebuilds bridge_objs (dist.cpp: bridge_dist_library_versions), test/tiny/ddp_parity and
# benchmarks/chai/bench_models_ddp through benchmarks/scaling/build_ddp.sh, and fails if any piece did not build
# (build_ddp.sh itself exits 0 on a failed compile).
set -uo pipefail
LOG=${CHAI_ROOT}/benchmarks/harness/results/build_${SLURM_JOB_ID:-local}.log
bash ${CHAI_ROOT}/benchmarks/scaling/build_ddp.sh 2>&1 | tee "$LOG"
if grep -qE "BUILD_FAIL|DIST_NOT_IN_ARCHIVE|BRIDGE BUILD FAILED" "$LOG" || ! grep -q "BUILT bench_models_ddp" "$LOG"; then
  echo "DDP BUILD FAILED"
  exit 2
fi
echo "DDP BUILD OK"
