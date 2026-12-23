#!/usr/bin/env bash
# Run a ChAI binary with the CUDA and libtorch runtime environment. Usage:
#   chai_run.sh <binary-path> [args...]
set -uo pipefail
ROOT=${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}
LIBTORCH=${LIBTORCH_DIR:-$ROOT/libtorch}
module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0   >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$LIBTORCH/lib:${LD_LIBRARY_PATH:-}
export CHPL_COMM=none CHPL_LAUNCHER=none
exec "$@"
