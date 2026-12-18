#!/bin/bash
# Run from the root of a Release checkout on the M5 Pro.
set -euo pipefail
if [[ $(uname -m) != arm64 || $(/usr/sbin/sysctl -n machdep.cpu.brand_string) != 'Apple M5 Pro' ]]; then
  echo "This experiment requires Apple M5 Pro." >&2; exit 1
fi
src=benchmarks/tensorops
out=${1:?supply a new result directory}
mkdir "$out"
export VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
model=${HUSH_MODEL_BUNDLE:-build-app/models/hush-real-model.tar.gz}
a=apps/resources/hush-demo-target.wav
b=apps/resources/hush-demo-background.wav
flags=(-std=c++20 -O3 -DNDEBUG -fobjc-arc -Iinclude -Iapps -Isrc -I"$src")
libs=(build/libmini_runtime.a -framework Foundation -framework Accelerate -framework Metal -framework CoreML -lz)
xcrun clang++ "${flags[@]}" "$src/sweep.mm" "${libs[@]}" -o "$out/sweep"
xcrun clang++ "${flags[@]}" -DVOICEFLOW_TENSOR_STUDY src/hush_df_metal.mm "$src/study.mm" \
  "${libs[@]}" -o "$out/study"
"$out/sweep" "$model" 35 >"$out/sweep.json"
measure_group(){
  local label=$1 cadence=$2 ticks=$3 rounds=$4
  shift 4
  local -a args
  for n in "$@"; do
    args=("$model" "$a" "$b" "$n" "$ticks" "$rounds" "$cadence")
    if [[ "$label" == float-* ]]; then args+=(--fp32); fi
    "$out/study" "${args[@]}" >"$out/$label-$n.json"
  done
}
measure_group hot hot 56 9 1 4 8 12 16 32 64 128
measure_group paced paced 120 6 8 32 64 128 1 16
measure_group float-hot hot 56 8 1 8 16 32 64 128
measure_group float-paced paced 120 4 8 32 64 128 15 16 24 28 48 96 1 4 31 33 63 65
if [[ -n ${2:-} ]]; then
  python3 -B "$src/audit.py" "$out" --continuous "$2" >"$out/summary.json"
else
  python3 -B "$src/audit.py" "$out" >"$out/summary.json"
fi
python3 -B "$src/view.py" "$out/summary.json" "$out/tensorops.html"
