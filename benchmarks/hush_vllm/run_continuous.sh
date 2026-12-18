#!/bin/bash
# Use a fresh directory outside the source tree. All dependencies are external.
set -euo pipefail
umask 077
root=$(pwd -P)
src=$(cd "$(dirname "$0")/../.." && pwd -P)
b="$src/benchmarks/hush_vllm"
if [[ "$root" != /Users/johankoi/Documents/* || "$src" == "$root" ||
      $(/usr/sbin/sysctl -n machdep.cpu.brand_string) != "Apple M5 Pro" ]]; then
    echo "Use an independent M5 Pro comparison directory under Documents." >&2
    exit 1
fi
export HOME="$root/home" TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export CLANG_MODULE_CACHE_PATH="$root/cache/clang" PYTHONDONTWRITEBYTECODE=1
export PATH="${VENV:-$root/.venv}/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HUSH_MODEL_BUNDLE="${HUSH_MODEL_BUNDLE:-$src/build-app/models/hush-real-model.tar.gz}"
export A="$src/apps/resources/hush-demo-target.wav" B="$src/apps/resources/hush-demo-background.wav"
sdk="${ONNXRUNTIME_SDK:-$root/ort}"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
python -B - "$src" "$sdk" <<'PY'
import sys,hashlib,json
from pathlib import Path
src,sdk=map(Path,sys.argv[1:])
info=json.loads((src/'benchmarks/hush_vllm/ort-sdk.json').read_text())
for file,sha in [*( (sdk/'include'/name,digest) for name,digest in info['headers'].items()),
                 (sdk/'lib/libonnxruntime.1.23.2.dylib',info['library_sha256'])]:
    if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
        raise ValueError(f"Unexpected SDK file: {file}")
PY
cmake -S "$src" -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DHUSH_MODEL_BUNDLE_PATH="$HUSH_MODEL_BUNDLE"
cmake --build build --parallel 6 --target monitor_export
out=$(mktemp -d "$root/replay.XXXXXXXX")
echo "$out"
build/bin/monitor_export "$HUSH_MODEL_BUNDLE" "$A" "$B" "$out/graph"
python -B "$b/export_onnx.py" "$HUSH_MODEL_BUNDLE" "$out/graph/hush-step.onnx"
xcrun clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -I"$src/apps" -I"$src/include" -I"$src/src" \
    -I"$b" -DVOICEFLOW_COMPARE_GRAPH -dynamiclib "$b/continuous_bridge.mm" \
    "$src/src/hush_runtime.cpp" build/libmini_runtime.a -framework Foundation -framework Accelerate \
    -framework Metal -framework CoreML -lz -o "$out/libcontinuous.dylib"
xcrun clang++ -std=c++20 -O3 -DNDEBUG -dynamiclib -I"$sdk/include" "$b/onnx_native.cpp" \
    -L"$sdk/lib" -lonnxruntime -Wl,-rpath,"$sdk/lib" -o "$out/libonnx_compare.dylib"
cd "$out"
if [[ "${1:-}" == "--long" ]]; then
    xcrun clang++ -std=c++20 -O3 -DNDEBUG -dynamiclib -I"$sdk/include" "$b/onnx_batch.cpp" \
        -L"$sdk/lib" -lonnxruntime -Wl,-rpath,"$sdk/lib" -o libonnx_batch.dylib
    python -B "$b/export_batched.py" graph
    bash "$b/run_long.sh"
    exec bash "$b/run_long.sh" --preopen
fi
mkdir -p series/native
for r in 1 2 3; do
    case "$r" in
      1) order=(voiceflow onnxruntime vllm voiceflow_cpu) ;;
      2) order=(onnxruntime voiceflow_cpu voiceflow vllm) ;;
      3) order=(vllm voiceflow voiceflow_cpu onnxruntime) ;;
    esac
    for e in "${order[@]}"; do
        f="series/$r-$e.json"
        python -B "$b/continuous_runner.py" "$e" 2000 "$f"
        gzip -n "$f"
        python -B "$b/verify_comparison.py" "$f.gz"
    done
done
python -B "$b/verify_comparison.py" series
for r in 1 2 3; do
    f="series/native/$r-onnxruntime.json"
    python -B "$b/continuous_runner.py" onnxruntime 2000 "$f" --native
    gzip -n "$f"
    python -B "$b/verify_comparison.py" "$f.gz"
done
python -B "$b/comparison_report.py" series hush-pk.html
