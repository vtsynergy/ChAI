#!/bin/bash
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --job-name=build_average
#SBATCH --output=dist_paper/parity_diag/results/build_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Compiles engine_average.chpl against the bridge library of the scaling binaries, which it does not rebuild.
# --ieee-float: the order of the float32 additions is what is tested.
# Needs 8 CPU cores, no GPU.
set -uo pipefail
ROOT=${CHAI_ROOT}
source "$ROOT/benchmarks/harness/env_a100.sh"
export PATH=${CHPL_HOME}/bin:$PATH CHPL_HOME=${CHPL_HOME} CHPL_COMM=none CHPL_LAUNCHER=none
cd "$ROOT"
python3 benchmarks/harness/binary_check.py --except dist_paper/parity_diag/build/engine_average || exit 1
echo "source_hash $(python3 benchmarks/harness/source_hash.py), commit $(git rev-parse --short=12 HEAD), $(hostname -s), $(date -Iseconds)"
# the flags of ${CHAI_ROOT}/chai_build.sh, plus the module path of BenchDdp
chpl --ccflags "-isystem $ROOT/libtorch/include" --ccflags "-isystem $ROOT/libtorch/include/torch/csrc/api/include" \
  --ccflags "-isystem $ROOT/bridge/include" --ccflags "-D_GLIBCXX_USE_CXX11_ABI=1" --ldflags "-L$ROOT/libtorch/lib" \
  --ldflags "-L$ROOT/build" --ldflags "-Wl,-rpath,$ROOT/libtorch/lib" --ldflags "-Wl,--copy-dt-needed-entries" \
  -ltorch_cuda -lc10_cuda -M "$ROOT/lib" -M "$ROOT/benchmarks/chai" --fast --ieee-float \
  dist_paper/parity_diag/engine_average.chpl -o dist_paper/parity_diag/build/engine_average || { echo "BUILD FAILED"; exit 2; }
echo "BUILD OK"
