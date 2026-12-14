#!/bin/bash
# macOS arm64. Build the probes outside the checkout, using only the local Hush bundle.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
model="${HUSH_MODEL_BUNDLE:-$root/build-app/models/hush-real-model.tar.gz}"
expected="45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6"
if [[ ! -f "$model" || "$(shasum -a 256 "$model" | cut -d ' ' -f 1)" != "$expected" ]]; then
  echo "This experiment requires the Hush bundle with SHA-256 $expected." >&2
  exit 1
fi
work="$(mktemp -d "${TMPDIR:-/tmp}/ahr-recovery.XXXXXXXX")"
echo "Experiment files: $work"
export HUSH_TRACE_ENABLED=0
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DHUSH_MODEL_BUNDLE_PATH="$model"
cmake --build "$work/build" --parallel 4 --target mini_runtime
libs=("$work/build/libmini_runtime.a" -framework Metal -framework Foundation -lz)
clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -Iinclude "$here/probe.mm" "${libs[@]}" -o "$work/probe"
if [[ "${RUN_METAL:-1}" == 1 ]]; then
  "$work/probe" metal "$model" apps/resources/hush-demo-target.wav "$work/metal.txt"
fi
"$work/probe" cpu "$model" apps/resources/hush-demo-target.wav "$work/cpu.txt"
mkdir "$work/src"
cp -R include "$work/"
cp src/hush_session.cpp src/onnx_plan.cpp "$work/src/"
patch -d "$work" -p1 -i "$here/state-only.patch"
clang++ -std=c++20 -O3 -DNDEBUG -I"$work/include" "$here/recovery.cpp" \
  "$work/src/hush_session.cpp" "$work/src/onnx_plan.cpp" "${libs[@]}" -o "$work/recovery"
"$work/recovery" "$model" apps/resources/hush-demo-target.wav forward \
  2>"$work/target-times.txt" | tee "$work/target-summary.txt"
"$work/recovery" "$model" apps/resources/hush-demo-background.wav reverse \
  2>"$work/background-times.txt" | tee "$work/background-summary.txt"
echo "Experiment files: $work"
