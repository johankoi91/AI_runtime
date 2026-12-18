#!/bin/bash
# Build a local handoff from the signed application and checked-in measurements.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "usage: $0 RELEASE_BUILD_DIR NEW_PACKAGE_DIR" >&2
  exit 64
fi
root=$(cd "$(dirname "$0")/.." && pwd)
app="$1/bin/VoiceFlowStage.app"
dst="$2"
resources="$root/apps/resources"
codesign --verify --deep --strict "$app"
python3 -B "$root/apps/voiceflow_showcase.py" | cmp - "$app/Contents/Resources/index.html"
for resource in HUSH-LICENSE.txt THIRD_PARTY_NOTICES.md; do
  cmp "$resources/$resource" "$app/Contents/Resources/$resource"
done
# Check the claims used by the presentation before copying the bundle.
python3 -B "$root/benchmarks/hush_system/verify_recovery.py" "$root/docs/heterogeneous/evidence/overload" --verify > /dev/null
python3 -B "$root/benchmarks/hush_vllm/verify_apple_capacity.py" "$root/docs/heterogeneous/evidence/apple-capacity" --verify > /dev/null
python3 -B -m unittest discover -s "$root/tests" -p 'test_*.py' -q
if otool -L "$app/Contents/MacOS/VoiceFlowStage" | grep -iq onnxruntime; then
  echo "unexpected external inference dependency" >&2
  exit 1
fi
mkdir "$dst"
python3 -B "$root/apps/package_voiceflow_core.py" "$dst/VoiceFlowCore.zip"
bundle="$dst/VoiceFlow"
mkdir -p "$bundle/Source"
ditto --norsrc "$app" "$bundle/VoiceFlowStage.app"
# Generate the CPU-only browser demo directly from this build's model.
# The native goldens are test inputs only, never live playback material.
(
  demo=$(mktemp -d "$dst/.monitor.XXXXXXXX")
  trap 'rm -rf -- "$demo"' EXIT
  "$1/bin/monitor_export" "$app/Contents/Resources/model.tar.gz" \
    "$root/apps/resources/hush-demo-target.wav" "$root/apps/resources/hush-demo-background.wav" "$demo/graph"
  python3 -B "$root/apps/package_monitor.py" "$demo/graph" "$bundle/VoiceFlow-Live.html"
)
cp "$resources/HUSH-LICENSE.txt" "$resources/THIRD_PARTY_NOTICES.md" "$bundle/"
cp "$root/docs/heterogeneous/final.html" "$bundle/VoiceFlow-Results.html"
cat > "$bundle/先读我.txt" <<'TEXT'
声流 Runtime 1.5｜本地演示
Apple Silicon · Hush 实时语音增强

1　听声音
打开 VoiceFlowStage.app 的「实时增强」。开始播放，调整背景人声音量，
切换混合原声、Hush 增强与实际交付。两段语音在本地实时混音，无需麦克风。

2　看实测
停止播放，切到「M5 Pro 实测」，或用浏览器打开 VoiceFlow-Results.html。
左右方向键切换计算路径、过载恢复、容量与对照。这里展示已记录的数据。

3　备用入口
VoiceFlow-Live.html 可在 Chrome 中离线使用 CPU 实时增强，
没有可用声卡时勾选「静音渲染」。播放结束后可保存最近 30 秒 WAV。

开发与复核
Source/docs/runtime.md　　　　　　　 接入接口、构建和测试
Source/docs/heterogeneous/README.md　 演示指南、实测数据和研发历程
在当前目录执行 shasum -a 256 -c SHA256SUMS 可核验文件完整性。

App 使用临时签名，未经 Apple 公证。含权重与合成音频的成品仅供本地演示。
对外分发前请阅读 THIRD_PARTY_NOTICES.md。
TEXT
# Include the source, reports and verification data.
(cd "$root" && COPYFILE_DISABLE=1 tar -cf - --exclude '.DS_Store' --exclude '__pycache__' --exclude '*.pyc' \
    --exclude '.github' \
    CMakeLists.txt apps src include tests examples docs benchmarks) | (cd "$bundle/Source" && tar -xf -)
(cd "$bundle" && python3 -B - <<'PY'
from pathlib import Path
from hashlib import sha256
files=sorted(f for f in Path('.').rglob('*') if f.is_file() and f != Path('SHA256SUMS'))
Path('SHA256SUMS').write_text(''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p}\n' for p in files))
PY
)
ditto -c -k --keepParent --norsrc "$bundle" "$dst/VoiceFlow-Hackday.zip"
# Verify the actual archive with a fresh extraction.
# The extracted copy is private to this run, including on failure.
(
  check_dir=$(mktemp -d "$dst/.verify.XXXXXXXX")
  trap 'rm -rf -- "$check_dir"' EXIT
  ditto -x -k "$dst/VoiceFlow-Hackday.zip" "$check_dir"
  (cd "$check_dir/VoiceFlow" && cmp VoiceFlow-Results.html Source/docs/heterogeneous/final.html &&
    python3 -B Source/tests/test_final_handoff.py && shasum -a 256 -c SHA256SUMS && codesign --verify --deep --strict VoiceFlowStage.app) > "$dst/verification.txt"
)
(cd "$dst" && shasum -a 256 VoiceFlow-Hackday.zip > VoiceFlow-Hackday.zip.sha256 &&
  shasum -a 256 VoiceFlowCore.zip > VoiceFlowCore.zip.sha256)
(cd "$dst" && cp VoiceFlow/VoiceFlow-{Live,Results}.html . &&
  shasum -a 256 VoiceFlow-Live.html VoiceFlow-Results.html VoiceFlow-Hackday.zip VoiceFlowCore.zip > SHA256SUMS &&
  shasum -a 256 -c SHA256SUMS)
