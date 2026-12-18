#!/bin/bash
# Use an independent M5 Pro comparison directory with the official 1.32.0
# macOS arm64 wheel, matching C++ headers, and the audited Hush graphs.
set -euo pipefail
b=$(cd "$(dirname "$0")" && pwd -P)
src=$(cd "$b/../.." && pwd -P)
[[ $(/usr/sbin/sysctl -n machdep.cpu.brand_string) == "Apple M5 Pro" ]]
[[ "$PWD" == /Users/johankoi/Documents/* ]]
: "${HUSH_MODEL_BUNDLE:?supply the FP32 Hush model path}"
: "${ORT_HEADERS:?supply the 1.32.0 session header directory}"
export TMPDIR="$PWD/tmp" HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" lib
mkdir results
ort=$(python -B -c 'import onnxruntime as ort, pathlib
assert ort.__version__=="1.32.0" and "CoreMLExecutionProvider" in ort.get_available_providers()
print(pathlib.Path(ort.__file__).parent/"capi"/"libonnxruntime.1.32.0.dylib")')
ln -s "$ort" lib/libonnxruntime.1.dylib
python -B "$b/apple_probe.py" apple132 --graph graph --steps 12
cmake -S "$src" -B build -DCMAKE_BUILD_TYPE=Release -DHUSH_MODEL_BUNDLE_PATH="$HUSH_MODEL_BUNDLE"
cmake --build build --target mini_runtime --parallel 6
cxx=(xcrun clang++ -std=c++20 -O3 -DNDEBUG -I"$src/include" -I"$src/src")
libs=(build/libmini_runtime.a -framework Foundation -framework Accelerate -framework Metal -framework CoreML -lz)
driver="$src/benchmarks/hush_system/residency.cpp"
"${cxx[@]}" "$driver" "${libs[@]}" -o cap
"${cxx[@]}" -DVOICEFLOW_COMPARE_GRAPH -I"$b" "$driver" "$src/src/hush_runtime.cpp" "${libs[@]}" -o cap-ext
"${cxx[@]}" -dynamiclib -DVOICEFLOW_COREML_COMPARE -I"$ORT_HEADERS" "$b/onnx_batch.cpp" "$ort" \
   -Wl,-rpath,"$PWD/lib" -o libapple.dylib
input=("$HUSH_MODEL_BUNDLE" "$src/apps/resources/hush-demo-target.wav" "$src/apps/resources/hush-demo-background.wav")
# Keep profiling out of measured sessions.
ORT_PROFILE="$PWD/official" HUSH_COMPARISON_LIBRARY="$PWD/libapple.dylib" \
  ./cap-ext --capacity "${input[@]}" 1 60 128 > smoke.json
voice() {
  for n in "$@"; do
    ./cap --capacity "${input[@]}" "$n" 3000 128 >>results/voice.jsonl
  done
}
coreml() {
  for n in "$@"; do
    ORT_ML_COMPUTE_UNITS=ALL HUSH_COMPARISON_LIBRARY="$PWD/libapple.dylib" \
      ./cap-ext --capacity "${input[@]}" "$n" 3000 128 >>results/coreml.jsonl
  done
}
voice 128 192 256 320 384 448 512 640 768
coreml 1 8 32 64 96 128
voice 576 1 8 32 64 96 512
coreml 192 256 320
voice 608 576 32
coreml 384 448 512
cp apple132/summary.json results/probe.json
python -B "$b/verify_apple_capacity.py" results
python -B "$b/verify_apple_capacity.py" results --verify
