#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --qos=tc_a100_normal_short
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=fusion_v2
#SBATCH --output=benchmarks/results_fusion/resweep_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
: "${CHAI_VENV:?set CHAI_VENV to the Python virtual environment}"
# For the max-pool, linear+ReLU and Inception fused ops: runs the C++ parity test,
# then sweeps the models these ops touch. Uses the bench binaries built by
# sbatch_fusion_dev.sh (no rebuild). Env: ARCH (results label), NRUN, MODELS.
# H200: sbatch -p h200_normal_q --qos=tc_h200_normal_short --gres=gpu:h200:1 --exclude= \
#              --export=ALL,ARCH=h200v2 benchmarks/scaling/sbatch_fusion_resweep.sh
set -uo pipefail
ROOT=${CHAI_ROOT}; cd "$ROOT"
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export ARCH="${ARCH:-a100v2}"
echo "=== node $(hostname) $(date -Iseconds) ARCH=$ARCH ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
P=build/fused_ops_parity_$SLURM_JOB_ID
g++ -O2 -std=c++17 test/tiny/fused_ops_parity.cpp -o $P \
    -I bridge/include -isystem libtorch/include -isystem libtorch/include/torch/csrc/api/include \
    -D_GLIBCXX_USE_CXX11_ABI=1 -Wl,--copy-dt-needed-entries -Wl,--no-as-needed \
    -L build -lbridge_objs -L libtorch/lib -Wl,-rpath,$ROOT/libtorch/lib \
    -ltorch -ltorch_cuda -ltorch_cpu -lc10 -lc10_cuda $(ls $ROOT/libtorch/lib/libcudart-*.so.12 | head -1) \
  && ./$P | grep -E "FAIL|PARITY" ; rm -f $P
export NRUN="${NRUN:-3}" MODELS="${MODELS:-alexnet googlenet vgg11 vgg16 vgg19 squeezenet nin lenet5}"
bash benchmarks/scaling/run_fusion_sweep.sh
echo; echo "### SUMMARY ###"
${CHAI_VENV}/bin/python benchmarks/scaling/summarize_fusion.py "$ROOT/benchmarks/results_fusion_$ARCH"
