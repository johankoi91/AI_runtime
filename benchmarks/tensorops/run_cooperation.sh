#!/bin/bash
# Link the regular Release library, with no experimental dispatch macros.
set -euo pipefail
b=benchmarks/tensorops
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} ]]; then
  echo "Usage: $0 NEW_RESULTS_DIR [CALIBRATION_DIR]" >&2
  exit 2
fi
out=$1
model=${HUSH_MODEL_BUNDLE:-build-app/models/hush-real-model.tar.gz}
a=apps/resources/hush-demo-target.wav
c=apps/resources/hush-demo-background.wav
# The regular library includes src/hush_m5_profile.inc via hush_gpu_planner.h.
if [[ $# -eq 2 ]]; then
  if [[ ! -d "$2" ]]; then
    echo "Calibration directory not found: $2" >&2
    exit 2
  fi
  python3 -B "$b/profile.py" "$2" | cmp - src/hush_m5_profile.inc
fi
mkdir "$out"
cmake --build build --parallel 6 --target hush_cooperation_tests hush_cooperation_runtime
build/bin/hush_cooperation_tests "$model" "$a" "$c"
build/bin/hush_cooperation_runtime "$model" "$a" "$c"
xcrun clang++ -std=c++20 -O3 -DNDEBUG -fobjc-arc -Iinclude -Iapps -Isrc \
  "$b/cooperation.mm" build/libmini_runtime.a -framework Foundation -framework Accelerate \
  -framework Metal -framework CoreML -lz -o "$out/cooperation"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
for r in 1 2 3;do
  modes=(auto shader)
  if [[ $r = 2 ]];then modes=(shader auto);fi
  for mode in "${modes[@]}";do
    args=("$model" "$a" "$c" 80)
    if [[ $mode = shader ]];then args+=(--shader);fi
    "$out/cooperation" "${args[@]}" >"$out/$r-$mode.json"
    gzip -n "$out/$r-$mode.json"
  done
done
python3 -B "$b/verify_cooperation.py" "$out" >"$out/summary.json"
python3 -B "$b/cooperation_report.py" "$out" "$out/report.html"
