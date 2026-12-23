#!/bin/bash
#SBATCH --partition=a100_normal_q
#SBATCH --exclude=tc-gpu001,tc-gpu002,tc-gpu003,tc-gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=fusion_dev
#SBATCH --output=benchmarks/results_fusion/dev_%j.out
: "${CHAI_ROOT:?set CHAI_ROOT to the ChAI repository root}"
# Conv-net fusion and channels_last development job: rebuilds the bridge (with
# fused_ops.cu), runs the C++ op-level parity test and the Chapel end-to-end test,
# rebuilds the benches, then one ChAI Graphs run (cl+fuse) each for AlexNet,
# GoogLeNet, VGG16 and ResNet-50.
set -uo pipefail
ROOT=${CHAI_ROOT}
cd "$ROOT"
echo "=== node $(hostname) $(date -Iseconds) ==="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
module load GCCcore/13.3.0 CUDA/12.6.0 >/dev/null 2>&1 || true
export LD_LIBRARY_PATH=/apps/arch/software/ZeroMQ/4.3.5-GCCcore-13.3.0/lib:$ROOT/libtorch/lib:${LD_LIBRARY_PATH:-}
export TORCH_CPP_LOG_LEVEL=ERROR
CMAKE=/apps/arch/software/CMake/4.0.3-GCCcore-14.3.0/bin/cmake

echo; echo "### BRIDGE (reconfigure + build, incl. nvcc fused_ops.cu) ###"
$CMAKE -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release 2>&1 | grep -E "ChAI|Error|error"
$CMAKE --build "$ROOT/build" --target bridge_objs -- -j16 2>&1 | grep -E "error|Error|warning: unused|nvcc|Built target" | head -40
ar t "$ROOT/build/libbridge_objs.a"

echo; echo "### OP-LEVEL PARITY + MICRO-TIMING (C++) ###"
g++ -O2 -std=c++17 test/tiny/fused_ops_parity.cpp -o build/fused_ops_parity \
    -I bridge/include -isystem libtorch/include -isystem libtorch/include/torch/csrc/api/include \
    -D_GLIBCXX_USE_CXX11_ABI=1 -Wl,--copy-dt-needed-entries -Wl,--no-as-needed \
    -L build -lbridge_objs -L libtorch/lib -Wl,-rpath,$ROOT/libtorch/lib \
    -ltorch -ltorch_cuda -ltorch_cpu -lc10 -lc10_cuda $(ls $ROOT/libtorch/lib/libcudart-*.so.12 | head -1) \
  || { echo PARITY_BUILD_FAIL; exit 2; }
./build/fused_ops_parity || echo "PARITY EXIT NONZERO"

echo; echo "### CHAPEL E2E (fusion_e2e.chpl) ###"
${CHAI_ROOT}/chai_build.sh test/tiny/fusion_e2e.chpl fusion_e2e --no-bridge || { echo E2E_BUILD_FAIL; exit 3; }
for cl in false true; do
  ./build/fusion_e2e -sFuseOps=true -sChannelsLast=$cl -sVerbose=false 2>&1 | grep -v "^\[bridge\]"
done

echo; echo "### REBUILD BENCHES ###"
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models.chpl bench_models --no-bridge || { echo BUILD_BENCH_FAIL; exit 4; }
${CHAI_ROOT}/chai_build.sh benchmarks/chai/bench_models_graphs.chpl bench_models_graphs --no-bridge || { echo BUILD_GRAPHS_FAIL; exit 5; }

echo; echo "### FIRST READING: ChAI Graphs, cl+fuse, AlexNet / GoogLeNet / VGG16 / ResNet50 ###"
for spec in "alexnet|-sModel=alexnet -sBatch=128 -sImgH=224 -sImgW=224 -sAlexPool=6" \
            "googlenet|-sModel=googlenet -sBatch=128" "vgg16|-sModel=vgg16 -sBatch=128 -sVggPool=1" \
            "resnet50|-sModel=resnet50 -sBatch=128"; do
  IFS='|' read -r m f <<< "$spec"
  echo "-- $m"
  timeout 400s ./build/bench_models_graphs $f -sDevice=gpu -sAdamMode=fused -sNumIters=30 -sWarmupIters=20 \
      -sChannelsLast=true -sFuseOps=true 2>/dev/null | grep -E "graphs throughput"
done
echo "=== DONE $(date -Iseconds) ==="
