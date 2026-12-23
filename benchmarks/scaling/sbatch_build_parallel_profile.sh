#!/usr/bin/env bash
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --job-name=chai_cr_build
#SBATCH --output=benchmarks/results_parallel_a100/build_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
#
# CPU-only build of bridge_objs, bench_parallel and bench_profile (linking against
# libtorch_cuda needs no GPU). Catches Chapel errors before the GPU jobs
# (sbatch_parallel.sh, sbatch_profile.sh) run.
set -uo pipefail
ROOT=${CHAI_ROOT}
mkdir -p "$ROOT/benchmarks/results_parallel_a100"

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0    >/dev/null 2>&1 || true
export PATH=${CHPL_HOME}/bin:$PATH
export CHPL_HOME=${CHPL_HOME}
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}

echo "=== build node $(hostname)  $(date -Iseconds) ==="

echo; echo "########## [1/3] bridge_objs ##########"
bash ${CHAI_ROOT}/chai_build.sh --bridge-only 2>&1 | tail -8

echo; echo "########## [2/3] bench_parallel ##########"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_parallel.chpl" bench_parallel --no-bridge 2>&1 | tail -25
if [[ -x "$ROOT/build/bench_parallel" ]]; then echo "OK bench_parallel built"; else echo "FAIL bench_parallel"; fi

echo; echo "########## [3/3] bench_profile ##########"
bash ${CHAI_ROOT}/chai_build.sh "$ROOT/benchmarks/chai/bench_profile.chpl" bench_profile --no-bridge 2>&1 | tail -25
if [[ -x "$ROOT/build/bench_profile" ]]; then echo "OK bench_profile built"; else echo "FAIL bench_profile"; fi

echo; echo "=== BUILD JOB DONE $(date -Iseconds) ==="
ls -la "$ROOT/build/bench_parallel" "$ROOT/build/bench_profile" 2>&1
