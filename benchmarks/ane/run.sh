#!/bin/bash
# Run from an independent M5 Pro checkout under Documents. Set ANE_PYTHON to
# a Python 3.11 interpreter with coremltools 9.0 and numpy 2.4.6 installed.
set -euo pipefail
umask 077
[[ $(uname -m) == arm64 && $(sysctl -n machdep.cpu.brand_string) == "Apple M5 Pro" &&
   $(pwd -P) == /Users/johankoi/Documents/* ]] || { echo 'Expected the M5 Pro under Documents.' >&2; exit 1; }
b=benchmarks/ane
export HOME="$PWD/ane/home" TMPDIR="$PWD/ane/tmp" CLANG_MODULE_CACHE_PATH="$PWD/ane/cache/clang"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${ANE_PYTHON:-ane/env/bin/python}
model=${HUSH_MODEL_BUNDLE:-build-app/models/hush-real-model.tar.gz}
a=apps/resources/hush-demo-target.wav
c=apps/resources/hush-demo-background.wav
[[ ! -e ane/out ]] || { echo 'Choose a fresh experiment directory.' >&2; exit 1; }
mkdir -p ane/out "$TMPDIR" "$HOME" "$CLANG_MODULE_CACHE_PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DHUSH_MODEL_BUNDLE_PATH="$model"
cmake --build build --parallel 6 --target monitor_export
build/bin/monitor_export "$model" "$a" "$c" ane/graph
"$py" "$b/export.py" ane/graph ane/models --precision fp16 fp32
"$py" "$b/export_nn.py" ane/graph ane/nn
for precision in fp16 fp32;do
  "$py" "$b/recurrent.py" ane/graph ane/models --precision "$precision" --batches 1 4 8 16 32 64 128
done
"$py" "$b/check_nn.py" ane ane/graph >ane/out/control.json
flags=(-std=c++20 -O3 -DNDEBUG -fobjc-arc -Iapps -Iinclude -Isrc -I"$b")
libs=(build/libmini_runtime.a -framework Foundation -framework Accelerate -framework Metal -framework CoreML -lz)
for tool in scan probe concurrency; do
  xcrun clang++ "${flags[@]}" "$b/$tool.mm" "${libs[@]}" -o "ane/$tool"
done
xcrun clang++ "${flags[@]}" -DVOICEFLOW_ANE_STUDY src/hush_plan.cpp "$b/chain.mm" "${libs[@]}" -o ane/chain
ane/scan ane/models >ane/out/scan.json
capture_rails(){
  local name=$1 count=$2 interval=$3
  shift 3
  sudo -v
  sudo -n /usr/bin/powermetrics --samplers cpu_power,gpu_power,ane_power,thermal \
      -i "$interval" -n "$count" --format plist | python3 -u benchmarks/hush_system/read_voiceflow_power.py --capture >"ane/out/$name.jsonl" &
  local sampler=$!
  sleep 1
  "$@" >"ane/out/$name.json"
  wait "$sampler"
  python3 benchmarks/hush_system/read_voiceflow_power.py "ane/out/$name" >"ane/out/$name-power.json"
}
capture_rails dual 1100 100 ane/concurrency "$model" ane/nn/enc-tile-32-fp32.mlpackage 3 2
for n in 1 4 8 16 32 64 128; do
  ane/chain "$model" "$a" "$c" "$n" 64 3 hot \
      shader,enc,dec,both,rnn,full,enc_cpu,dec_cpu,rnn32,mlenc,mldec,batch_enc,batch_dec,rnn_cpu >"ane/out/hot-$n.json"
done
capture_rails placement 425 200 ane/probe 2 ane/nn/{point,stem,enc,dec}-tile-32-fp32.mlpackage \
    ane/nn/enc-batch-32-fp32.mlpackage ane/nn/enc-tile-{1,8,128}-fp32.mlpackage \
    ane/nn/dec-tile-128-fp32.mlpackage ane/models/enc-tile-32-fp16.mlpackage \
    ane/models/recurrent-tile-{1,4,8,16,32,64,128}-fp16.mlpackage ane/models/recurrent-tile-32-fp32.mlpackage
for n in 1 8 32 64 128; do
  ane/chain "$model" "$a" "$c" "$n" 150 3 paced shader,enc,dec,both,rnn,full >"ane/out/paced-$n.json"
done
capture_rails soak 1120 200 ane/chain "$model" "$a" "$c" 64 3000 1 paced shader,enc,dec,rnn,full
"$py" "$b/audit.py" ane/out >ane/out/summary.json
"$py" "$b/view.py" ane/out/summary.json ane/report.html
