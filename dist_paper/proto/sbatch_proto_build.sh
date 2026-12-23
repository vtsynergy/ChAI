#!/bin/bash
#SBATCH --partition=normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=proto_build
#SBATCH --output=dist_paper/proto/logs/build_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Chapel-driven DDP prototype build on a CPU node:
# 1. the bridge objects, bridge/lib/dist_native.cpp included, compiled with the flags of
#    build/CMakeFiles/bridge.dir/flags.make into dist_paper/proto/build_bridge; build/ and its binaries are untouched
# 2. proto_ddp_parity.chpl under the GPU locale model with GASNet ibv (the spike's Chapel 2.8 runtime), with
#    --report-gpu: which loops the compiler made GPU-eligible (input to the issuer-placement check)
# 3. bench_chapel_ddp.chpl, the timing program of Chapel-driven DDP, the same way
# Both launchers are then relinked with Chapel's gasnetrun_ibv launcher source in place of slurm-gasnetrun_ibv,
# which can only request a new job, as in Chapel's runtime/etc/Makefile.launcher but outside the Chapel install.
set -uo pipefail
ROOT=${CHAI_ROOT}
PROTO=$ROOT/dist_paper/proto
JOB=${SLURM_JOB_ID:-local}
mkdir -p "$PROTO/build" "$PROTO/build_bridge" "$PROTO/logs"
echo "=== proto build on $(hostname), job $JOB, $(date -Iseconds) ==="
SOURCE_HASH_START=$(python3 "${CHAI_ROOT}/benchmarks/harness/source_hash.py")
echo "source_hash $SOURCE_HASH_START, commit $(git -C "${CHAI_ROOT}" rev-parse --short=12 HEAD)"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true

CXX=/apps/arch/software/GCCcore/13.3.0/bin/c++
CXX_DEFINES="-DCHAI_HAS_FUSED_CUDA=1 -DUSE_C10D_GLOO -DUSE_C10D_NCCL -DUSE_DISTRIBUTED -DUSE_RPC -DUSE_TENSORPIPE"
CXX_INCLUDES="-I$ROOT/bridge/include -isystem $ROOT/libtorch/include -isystem $ROOT/libtorch/include/torch/csrc/api/include -isystem /apps/common/software/CUDA/12.6.0/include"
CXX_FLAGS="-std=c++23 -D_GLIBCXX_USE_CXX11_ABI=1 -O3 -DNDEBUG -std=gnu++20 -fPIC"
NCCL_INCLUDE="-I$ROOT/bridge/third_party/nccl-2.21.5"
compile() {
  local source=$1 extra=$2
  $CXX $CXX_DEFINES $extra $CXX_INCLUDES $CXX_FLAGS -c "$ROOT/bridge/lib/$source.cpp" \
    -o "$PROTO/build_bridge/$source.cpp.o" > "$PROTO/logs/bridge_${source}_$JOB.log" 2>&1
}
compile bridge "" & bridgePid=$!
compile dist "-DUSE_C10D -DUSE_C10D_NCCL -DUSE_DISTRIBUTED $NCCL_INCLUDE" & distPid=$!
compile dist_native "$NCCL_INCLUDE" & nativePid=$!
failed=0
for entry in "bridge $bridgePid" "dist $distPid" "dist_native $nativePid"; do
  set -- $entry
  if ! wait "$2"; then echo "BRIDGE COMPILE FAILED: $1"; grep -E "error" "$PROTO/logs/bridge_$1_$JOB.log" | head -30; failed=1; fi
done
[ "$failed" = 0 ] || exit 2
# the prototype does not change fused_ops.cu: reuse its nvcc object from build/
cp "$ROOT/build/chai_fused_ops.o" "$PROTO/build_bridge/chai_fused_ops.o"
bridgeArchive="$PROTO/build_bridge/libbridge_objs.a"
[ -e "$bridgeArchive" ] && mv "$bridgeArchive" "$PROTO/build_bridge/libbridge_objs_previous.a"
ar rcs "$bridgeArchive" "$PROTO"/build_bridge/bridge.cpp.o "$PROTO"/build_bridge/dist.cpp.o \
  "$PROTO"/build_bridge/dist_native.cpp.o "$PROTO"/build_bridge/chai_fused_ops.o || { echo "ARCHIVE FAILED"; exit 2; }
# nm into a file first: with pipefail, nm | grep -q fails when grep exits early
nm "$bridgeArchive" > "$PROTO/logs/bridge_symbols_$JOB.txt" 2>/dev/null
for symbol in bridge_backward_start bridge_backward_join bridge_native_ddp_bucket_ready bridge_native_ddp_set_race_test \
              bridge_dist_runtime_settings; do
  grep -q " T $symbol$" "$PROTO/logs/bridge_symbols_$JOB.txt" || { echo "MISSING SYMBOL $symbol"; exit 2; }
done
echo "bridge objects: $bridgeArchive"

source "$ROOT/dist_paper/spike/spike_env.sh"
printchplenv --all --simple | grep -E "CHPL_(COMM|COMM_SUBSTRATE|LOCALE_MODEL|GPU|GPU_ARCH|GPU_MEM_STRATEGY|LAUNCHER|TASKS)="
cd "$PROTO"
# buildProgram <name> [more chpl flags]: build/<name> (launcher) and build/<name>_real, with a provenance file
buildProgram() {
  local name=$1; shift
  chpl --fast --report-gpu "$name.chpl" -M "$ROOT/lib" -M "$PROTO" "$@" \
    --ccflags "-isystem $ROOT/libtorch/include" --ccflags "-isystem $ROOT/libtorch/include/torch/csrc/api/include" \
    --ccflags "-isystem $ROOT/bridge/include" --ccflags "-D_GLIBCXX_USE_CXX11_ABI=1" \
    --ldflags "-L$PROTO/build_bridge" --ldflags "-L$ROOT/libtorch/lib" --ldflags "-Wl,-rpath,$ROOT/libtorch/lib" \
    --ldflags "-Wl,--copy-dt-needed-entries" -ltorch_cuda -lc10_cuda -lstdc++ -ldl \
    -o "build/$name" > "logs/chpl_${name}_$JOB.log" 2>&1 \
    || { echo "CHPL BUILD FAILED: $name"; grep -vE "^\S+:[0-9]+: (note|warning)" "logs/chpl_${name}_$JOB.log" | tail -40; return 2; }
  [ "build/${name}_real" -nt "logs/bridge_symbols_$JOB.txt" ] || { echo "CHPL BUILD FAILED: no new build/${name}_real"; return 2; }
  # GPU-eligible loops in ChAI's modules and the prototype (the rest are Chapel's own modules)
  grep -E "(/lib/|/proto/|/benchmarks/chai/)[A-Za-z_]+\.chpl" "logs/chpl_${name}_$JOB.log" > "logs/report_gpu_${name}_$JOB.log"
  echo "$name: GPU-eligibility report lines in ChAI sources: $(wc -l < "logs/report_gpu_${name}_$JOB.log") (logs/report_gpu_${name}_$JOB.log)"
  echo "$SOURCE_HASH_START $(git -C "$ROOT" rev-parse --short=12 HEAD)" > "build/$name.provenance"
  echo "BUILT $name $(date -Iseconds)"
}

# relinkLauncher <name>: build/<name> becomes Chapel's gasnetrun_ibv launcher for build/<name>_real
relinkLauncher() {
  local name=$1 work=build/launcher_$1_$JOB
  local flags="$(echo $("$CHPL_HOME/util/config/compileline" --includes-and-defines))"
  local libraries=$CHPL_HOME/lib/linux64/gnu/x86_64/loc-gpu/comm-gasnet/ibv/large/tasks-qthreads/launch-slurm-gasnetrun_ibv/tmr-generic/unwind-bundled/mem-jemalloc/atomics-cstdlib/lib_pic-none/san-none
  local gasnetPath=gasnet/install/linux64-x86_64-none-llvm-none/substrate-ibv/seg-large/bin/
  # kept by --savec: the program's own part of its launcher (launcher_support.c, compiled by chpl)
  [ -e "$work/$name.tmp_launcher.o" ] || { echo "LAUNCHER FAILED: --savec kept no $name.tmp_launcher.o"; ls "$work" | head -30; return 2; }
  (cd "$work" && cc -O2 -DLAUNCHER $flags -DLAUNCH_PATH=$gasnetPath \
          -c "$CHPL_HOME/runtime/src/launch/gasnetrun_ibv/launch-gasnetrun_ibv.c" -o launch-gasnetrun_ibv.o \
    && cc -o launcher "$name.tmp_launcher.o" launch-gasnetrun_ibv.o "$libraries/main_launcher.o" -L"$libraries" -lchpllaunch -lm) \
    > "logs/launcher_${name}_$JOB.log" 2>&1 || { echo "LAUNCHER FAILED: $name"; tail -30 "logs/launcher_${name}_$JOB.log"; return 2; }
  mv "build/$name" "$work/slurm_launcher"
  cp "$work/launcher" "build/$name"
  # what it would start; no variable but these, since it forwards its whole environment
  env -i HOME="$HOME" PATH="$PATH" CHPL_LAUNCHER_REAL_WRAPPER="$ROOT/benchmarks/harness/bind_rank.py" \
    "build/$name" -nl 2 --dry-run > "logs/launcher_dry_run_${name}_$JOB.log" 2>&1
  grep -o "^[^ ]*gasnetrun_ibv -n 2 -N 2 -c 0 -E" "logs/launcher_dry_run_${name}_$JOB.log" \
    || { echo "LAUNCHER FAILED: $name does not call gasnetrun_ibv"; head -5 "logs/launcher_dry_run_${name}_$JOB.log"; return 2; }
  grep -o "bind_rank.py [^ ]*${name}_real.*" "logs/launcher_dry_run_${name}_$JOB.log" || { echo "LAUNCHER FAILED: no wrapper"; return 2; }
  "build/$name" --about | grep -E "version|CHPL_(COMM|COMM_SUBSTRATE|LOCALE_MODEL|GPU|LAUNCHER):" || { echo "LAUNCHER FAILED: --about"; return 2; }
  echo "RELINKED $name $(date -Iseconds)"
}

buildProgram proto_ddp_parity --savec "build/launcher_proto_ddp_parity_$JOB" || exit 2
relinkLauncher proto_ddp_parity || exit 2
buildProgram bench_chapel_ddp -M "$ROOT/benchmarks/chai" --savec "build/launcher_bench_chapel_ddp_$JOB" || exit 2
relinkLauncher bench_chapel_ddp || exit 2
ls -la build/
[ "$(python3 "${CHAI_ROOT}/benchmarks/harness/source_hash.py")" = "$SOURCE_HASH_START" ] || echo "WARNING: sources changed during this job (source_hash at start $SOURCE_HASH_START)"
echo "PROTO BUILD OK $(date -Iseconds)"
