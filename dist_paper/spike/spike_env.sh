: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHPL_HOME:?set CHPL_HOME to the Chapel 2.8.0 installation}"
# Environment for the feasibility spike: ChAI's Chapel 2.8 with GASNet over InfiniBand and the GPU locale model.
# Reuses the GASNet ibv build in chapel-2.8.0. The flat runtimes ChAI uses are not touched.
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1
export CHPL_HOME=${CHPL_HOME}
export PATH=$CHPL_HOME/bin/linux64-x86_64:$CHPL_HOME/util:$PATH
export CHPL_LLVM=bundled CHPL_TARGET_COMPILER=llvm CHPL_TARGET_CPU=none CHPL_TASKS=qthreads
export CHPL_LOCALE_MODEL=gpu CHPL_GPU=nvidia CHPL_GPU_ARCH=sm_80 CHPL_CUDA_PATH=$EBROOTCUDA
export CHPL_COMM=gasnet CHPL_COMM_SUBSTRATE=ibv CHPL_GASNET_SEGMENT=large CHPL_LAUNCHER=slurm-gasnetrun_ibv
export CHAI_ROOT=${CHAI_ROOT}
export SPIKE_DIR=$CHAI_ROOT/dist_paper/spike
export LD_LIBRARY_PATH=$CHAI_ROOT/libtorch/lib:$EBROOTCUDA/lib64:${LD_LIBRARY_PATH:-}
