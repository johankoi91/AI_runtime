#!/bin/bash
# This path has no RTC, network, microphone, GUI or third-party SDK dependency.
set -euo pipefail
if [[ $# != 1 && $# != 4 ]]; then
  echo "usage: $0 BIN_DIR [HUSH_MODEL AUDIO_DIR NEW_OUTPUT_DIR]" >&2
  exit 64
fi
[[ "$(sysctl -n machdep.cpu.brand_string)" == "Apple M5 Pro" ]] ||
  { echo "Use the M5 Pro lab Mac for verification." >&2; exit 1; }
bin="$1"
export HUSH_TRACE_ENABLED=0
"$bin/voice_runtime_tests"
"$bin/compute_scheduler_tests"
"$bin/voiceflow_example"
if [[ $# == 1 ]]; then exit 0; fi
out="$4"
mkdir "$out"
here="$(cd "$(dirname "$0")" && pwd)"
verify="${VOICEFLOW_VERIFY:-$here/../tests/verify_voice_runtime.py}"
export HUSH_MODEL_BUNDLE="$2"
"$bin/mini_runtime_tests" > "$out/regression.txt"
HUSH_MEMORY_ITERATIONS=128 "$bin/hush_memory_tests" > "$out/memory.txt"
"$bin/voiceflow_tests" "$2" "$3/hush-demo-target.wav" "$3/hush-demo-background.wav" > "$out/stream.json"
"$bin/voiceflow_demo" "$2" "$3/hush-demo-target.wav" "$3/hush-demo-background.wav" "$out"
"${PYTHON:-python3}" "$verify" "$out" > "$out/runtime-summary.json"
cat "$out/runtime-summary.json"
