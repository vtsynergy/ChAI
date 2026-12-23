#!/usr/bin/env bash
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# Nsight Systems traces of the ChAI and PyTorch GPT training steps (same libtorch
# kernels on both). The GPU-kernel summaries should match; the front-ends differ
# in CUDA-API and host time. Also runs torch.profiler on the PyTorch side for a
# kernel table. Run on a GPU node.
set -uo pipefail
ROOT=${CHAI_ROOT}
OUT=$ROOT/benchmarks/profile
PY=${CHAI_VENV}/bin/python
mkdir -p "$OUT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR

GPTARGS_CHAI="-sModel=gpt -sDevice=gpu -sBatch=16 -sSeqLen=128 -sEmbDim=512 -sNHead=8 -sNumLayers=4 -sDimFf=2048 -sVocab=512 -sNumIters=10 -sWarmupIters=5"
GPTARGS_PT="--model gpt --device cuda --batch 16 --seq 128 --emb-dim 512 --n-head 8 --num-layers 4 --dim-ff 2048 --vocab 512 --iters 10 --warmup 5 --threads 1"

echo "===== nsys: ChAI GPT ====="
nsys profile -t cuda -o "$OUT/chai_gpt" --force-overwrite true \
    "$ROOT/build/bench_models" $GPTARGS_CHAI >/dev/null 2>&1 || echo "nsys chai failed"
echo "===== nsys: PyTorch GPT ====="
nsys profile -t cuda -o "$OUT/pt_gpt" --force-overwrite true \
    "$PY" "$ROOT/benchmarks/pytorch/bench_models.py" $GPTARGS_PT >/dev/null 2>&1 || echo "nsys pt failed"

echo ""
echo "########## ChAI GPU-kernel summary (top) ##########"
nsys stats --report cuda_gpu_kern_sum --format table "$OUT/chai_gpt.nsys-rep" 2>/dev/null | head -18
echo ""
echo "########## PyTorch GPU-kernel summary (top) ##########"
nsys stats --report cuda_gpu_kern_sum --format table "$OUT/pt_gpt.nsys-rep" 2>/dev/null | head -18
echo ""
echo "########## ChAI CUDA-API summary (host side) ##########"
nsys stats --report cuda_api_sum --format table "$OUT/chai_gpt.nsys-rep" 2>/dev/null | head -14
echo ""
echo "########## PyTorch CUDA-API summary (host side) ##########"
nsys stats --report cuda_api_sum --format table "$OUT/pt_gpt.nsys-rep" 2>/dev/null | head -14

echo ""
echo "########## torch.profiler (PyTorch GPT, CUDA self-time top-10) ##########"
$PY - <<PYEOF
import sys, torch
sys.path.insert(0, "$ROOT/benchmarks/pytorch")
from models import GPT
dev = torch.device("cuda")
m = GPT(512, 512, 8, 4, 2048, max_len=128).to(dev).train()
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
x = (torch.arange(16*128, device=dev) % 512).reshape(16,128)
y = (torch.arange(16*128, device=dev) % 512)
def step():
    opt.zero_grad(set_to_none=True)
    lo = m(x); loss = torch.nn.functional.cross_entropy(lo.reshape(-1,512), y)
    loss.backward(); opt.step()
for _ in range(5): step()
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10): step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
print("peak CUDA mem:", torch.cuda.max_memory_allocated()//1024//1024, "MiB")
PYEOF
echo "[profile] traces -> $OUT/{chai_gpt,pt_gpt}.nsys-rep"
