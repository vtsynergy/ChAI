#!/bin/bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Environment for harness runs on ARC A100 nodes (same as benchmarks/scaling/ddp_sweep_body.sh).
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
CHAI_ROOT=${CHAI_ROOT}
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$CHAI_ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=0
