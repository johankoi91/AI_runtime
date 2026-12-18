#!/bin/bash
# Execute from the isolated comparison directory. The runtime checkout is read-only.
set -euo pipefail
umask 077
root=$(pwd -P)
code=$(cd "$(dirname "$0")" && pwd -P)
runtime=$(cd "${VOICEFLOW_SOURCE:-../runtime}" && pwd -P)
if [[ $(uname -m) != arm64 || $(/usr/sbin/sysctl -n machdep.cpu.brand_string) != "Apple M5 Pro" ||
      "$root" != /Users/johankoi/Documents/* || "$root" == "$runtime" ]]; then
    echo 'Run in a separate benchmark directory under Documents on the M5 Pro.' >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH CONDA_PREFIX
export PATH="$root/.venv/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HOME="$root/toolchain/home" TMPDIR="$root/toolchain/tmp"
export XDG_CACHE_HOME="$root/toolchain/cache" XDG_CONFIG_HOME="$root/toolchain/config"
export CLANG_MODULE_CACHE_PATH="$XDG_CACHE_HOME/clang" VLLM_CONFIG_ROOT="$XDG_CONFIG_HOME/vllm"
export HF_HOME="$XDG_CACHE_HOME/hf" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_TARGET_DEVICE=cpu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CPU_OMP_THREADS_BIND=nobind VLLM_CPU_KVCACHE_SPACE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HUSH_MODEL_BUNDLE="$runtime/build-app/models/hush-real-model.tar.gz"
export A="$runtime/apps/resources/hush-demo-target.wav" B="$runtime/apps/resources/hush-demo-background.wav"
py="$root/.venv/bin/python"
[[ -x "$py" && -f "$HUSH_MODEL_BUNDLE" && -f "$A" && -f "$B" ]] || {
    echo "Missing .venv, Hush model or audio. Check setup.sh and VOICEFLOW_SOURCE." >&2
    exit 1
}
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
cmake -S "$runtime" -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DHUSH_MODEL_BUNDLE_PATH="$HUSH_MODEL_BUNDLE"
cmake --build build --target monitor_export --parallel 6
xcrun clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -dynamiclib -mmacosx-version-min=14.0 \
    -I"$runtime/apps" -I"$runtime/include" "$code/bridge.mm" build/libmini_runtime.a \
    -framework Foundation -framework Accelerate -framework Metal -framework CoreML \
    -lz -o libvoiceflow_bench.dylib
mkdir -p runs
out=$(mktemp -d "$root/runs/$(date +%Y%m%d-%H%M%S).XXXXXX")
echo "Results under $out"
build/bin/monitor_export "$HUSH_MODEL_BUNDLE" "$A" "$B" "$out/graph"
"$py" "$code/export_onnx.py" "$HUSH_MODEL_BUNDLE" "$out/graph/hush-step.onnx"
cp libvoiceflow_bench.dylib "$out/"
cd "$out"
"$py" "$code/benchmark.py" "$@"
