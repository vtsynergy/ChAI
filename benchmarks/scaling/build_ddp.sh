#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Compile-only: bridge_objs (with dist.cpp), test/tiny/ddp_parity, bench_models_ddp.
# Run on a compute node (CPU is enough), e.g.
#   srun --account=$SBATCH_ACCOUNT --partition=normal_q -c 16 --mem=32G -t 40 bash benchmarks/scaling/build_ddp.sh
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake
echo "=== build_ddp on $(hostname) $(date -Iseconds) ==="
$CMAKE -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release "-DTORCH_CUDA_ARCH_LIST=8.0;9.0" 2>&1 | grep -E "Error|error"
$CMAKE --build "$ROOT/build" --target bridge_objs -- -j16 2>&1 | grep -E "error|Error|warning: .*dist|Built target" | head -40
ar t build/libbridge_objs.a | grep -q dist.cpp.o || { echo "DIST_NOT_IN_ARCHIVE"; exit 2; }
# a binary counts as built only if it is newer than this point
STAMP=${TMPDIR:-/tmp}/build_ddp_stamp_${SLURM_JOB_ID:-local}
touch "$STAMP"
for spec in "test/tiny/ddp_parity.chpl ddp_parity" "benchmarks/chai/bench_models_ddp.chpl bench_models_ddp"; do
  set -- $spec
  ${CHAI_ROOT}/chai_build.sh $1 $2 --no-bridge 2>&1 | grep -v "^\[chpl\]" | head -40
  [ -x build/$2 ] && [ build/$2 -nt "$STAMP" ] && echo "BUILT $2" || echo "BUILD_FAIL $2"
done
echo "=== done $(date -Iseconds) ==="
