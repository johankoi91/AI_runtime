#!/bin/bash
# Run from the comparison replay directory after run_continuous.sh --long builds the plugins.
set -euo pipefail
b=$(cd "$(dirname "$0")" && pwd -P)
out=long
widths=(1 8 32 64)
unset VOICEFLOW_COMPARE_PREOPEN
if [[ ${1:-} == "--preopen" ]]; then
    out=preopen
    widths=(32 64)
    export VOICEFLOW_COMPARE_PREOPEN=1
fi
mkdir -p "$out"
for n in "${widths[@]}"; do
    case $n in
      1) order=(voiceflow onnxruntime vllm onnx_batch) ;;
      8) order=(onnxruntime vllm onnx_batch voiceflow) ;;
      32) order=(vllm onnx_batch voiceflow onnxruntime) ;;
      64) order=(onnx_batch voiceflow onnxruntime vllm) ;;
    esac
    for label in "${order[@]}"; do
        dest="$out/$label-$n.json"
        if [[ -f $dest.gz ]]; then continue; fi
        runner=$label
        flags=(--streams "$n")
        case "$label" in
           onnxruntime) flags+=(--native);;
           onnx_batch) runner=onnxruntime; flags+=(--native --batched);;
        esac
        echo "$(date -u) $label $n"
        python -B "$b/continuous_runner.py" "$runner" 30000 "$dest" "${flags[@]}"
        gzip -1n "$dest"
    done
done
if [[ "$out" == preopen ]]; then
    python -B "$b/verify_long.py" "$out" --preopen
    python -B "$b/verify_long.py" "$out" --preopen --verify
else
    python -B "$b/verify_long.py" "$out"
    python -B "$b/verify_long.py" "$out" --verify
fi
