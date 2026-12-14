#!/bin/bash
# Run from a local checkout with the existing Hush bundle. Never changes the source tree.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
model="${HUSH_MODEL_BUNDLE:-$PWD/build-app/models/hush-real-model.tar.gz}"
[[ "$(shasum -a 256 "$model" | cut -d ' ' -f 1)" == 45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6 ]] || exit 1
work="$(mktemp -d "${TMPDIR:-/private/tmp}/ahr-pace.XXXXXXXX")"
echo "$work"
cp -R include src "$work/"
patch -d "$work" -p1 -i "$here/state-only.patch"
patch -d "$work" -p1 -i "$here/last-two.patch"
export HUSH_TRACE_ENABLED=0
options=()
if [[ "${1:-}" == "m2" || "${1:-}" == "m5" ]]; then
  options=(-DHOLDOUT "-DPOLICY_FILE=\"$1-policy.h\"")
elif [[ -n "${1:-}" ]]; then
  echo "Use m2 or m5 to test the frozen policies. Omit for calibration." >&2
  exit 1
fi
clang++ ${options[@]+"${options[@]}"} -std=c++20 -O3 -DNDEBUG -I"$work/include" "$here/deadline.cpp" \
  "$work"/src/*.cpp "$work"/src/backend/cpu_backend.cpp "$work"/src/kernels/cpu/*.cpp \
  -lz -o "$work/deadline"
if [[ "${BUILD_ONLY:-0}" == 1 ]]; then exit 0; fi
for track in target background; do
  "$work/deadline" "$model" "apps/resources/hush-demo-$track.wav" > "$work/$track.txt"
done
echo "$work"
