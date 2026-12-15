#!/bin/bash
# Run on the M5 Pro. Usage: run_voiceflow.sh BIN_DIR MODEL AUDIO_DIR NEW_OUTPUT_DIR
# BIN_DIR is the CMake build's bin directory, or a staged copy of those tools.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: $0 BIN_DIR MODEL AUDIO_DIR NEW_OUTPUT_DIR" >&2; exit 64; }
[[ "$(sysctl -n machdep.cpu.brand_string)" == "Apple M5 Pro" ]] ||
  { echo "VoiceFlow measurements must run on the M5 Pro." >&2; exit 1; }
bin="$1"
export HUSH_MODEL_BUNDLE="$2" HUSH_TRACE_ENABLED=0
main="$3/hush-demo-target.wav"
other="$3/hush-demo-background.wav"
out="$4"
here="$(cd "$(dirname "$0")" && pwd)"
[[ "$(shasum -a 256 "$2" | cut -d ' ' -f 1)" == 45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6 ]] ||
  { echo "This recorded protocol is specific to the pinned Hush bundle." >&2; exit 1; }
mkdir "$out"
"$bin/mini_runtime_tests" > "$out/regression.txt"
"$bin/compute_scheduler_tests" > "$out/scheduler.txt"
HUSH_MEMORY_ITERATIONS=128 "$bin/hush_memory_tests" > "$out/memory.txt"
"$bin/voiceflow_tests" "$2" "$main" "$other" > "$out/tests.json"
"$bin/voiceflow_recovery" "$2" "$main" "$other" > "$out/recovery.json"
"$bin/voiceflow_rtc_tests" > "$out/rtc-tests.json"
if [[ -x "$bin/voiceflow_rtc_agora" ]]; then
  "$bin/voiceflow_rtc_agora" > "$out/agora.json"
fi
"$bin/voiceflow_rtc" "$2" "$main" "$other" "$out"
"$bin/voiceflow_quality" "$2" "$main" "$other" > "$out/quality.json"
"$bin/voiceflow_demo" "$2" "$main" "$other" "$out"
"$bin/voiceflow_metal" --counters > "$out/counters.json"
"$bin/voiceflow_metal" --trace > "$out/phases.json"
"$bin/voiceflow_metal" > "$out/metal.json"
core_status=0
for size in 1 32; do
  "$bin/voiceflow_coreml" "$2" 100 "$size" --compensated > "$out/coreml-$size.json" || {
    rc=$?
    [[ $rc == 2 ]] || exit "$rc"
    core_status=2
  }
done
"${PYTHON:-python3}" "$here/voiceflow_report.py" "$out"
"$bin/VoiceFlow.app/Contents/MacOS/VoiceFlow" --check "$out/replay.html" \
  --screenshot "$out/preview.png" > "$out/ui.json"
echo "Replay: $out/replay.html"
if (( core_status == 2 )); then
  echo "Optional Core ML configuration failed its gate. See summary.json." >&2
fi
exit "$core_status"
