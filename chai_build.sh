#!/usr/bin/env bash
# ChAI dev build helper (CUDA libtorch). Usage:
#   chai_build.sh <src.chpl> <outname> [--no-bridge]   # build bridge_objs (unless --no-bridge) then compile src
#   chai_build.sh --bridge-only                         # rebuild bridge_objs only
set -uo pipefail
ROOT=${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}
LIBTORCH=${LIBTORCH_DIR:-$ROOT/libtorch}

module load GCCcore/13.3.0 >/dev/null 2>&1 || true
module load CUDA/12.6.0   >/dev/null 2>&1 || true
export PATH=${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}/bin:$PATH
export CHPL_HOME
export CHPL_COMM=none CHPL_LAUNCHER=none
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$LIBTORCH/lib:${LD_LIBRARY_PATH:-}
CMAKE=${CMAKE:-/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake}

CHPL_FLAGS=(
  --ccflags "-isystem $LIBTORCH/include"
  --ccflags "-isystem $LIBTORCH/include/torch/csrc/api/include"
  --ccflags "-isystem $ROOT/bridge/include"
  --ccflags "-D_GLIBCXX_USE_CXX11_ABI=1"
  --ldflags "-L$LIBTORCH/lib"
  --ldflags "-L$ROOT/build"
  --ldflags "-Wl,-rpath,$LIBTORCH/lib"
  --ldflags "-Wl,--copy-dt-needed-entries"
  -ltorch_cuda
  -lc10_cuda
  -M "$ROOT/lib"
  --fast
)

if [[ "${1:-}" == "--bridge-only" ]]; then
  echo "[build] bridge_objs"
  $CMAKE --build "$ROOT/build" --target bridge_objs -- -j8
  exit $?
fi

SRC="$1"; OUT="$2"; shift 2 || true
if [[ "${1:-}" != "--no-bridge" ]]; then
  echo "[build] bridge_objs"
  $CMAKE --build "$ROOT/build" --target bridge_objs -- -j8 || { echo "BRIDGE BUILD FAILED"; exit 2; }
fi
echo "[chpl] $SRC -> $ROOT/build/$OUT"
chpl "${CHPL_FLAGS[@]}" "$SRC" -o "$ROOT/build/$OUT"
