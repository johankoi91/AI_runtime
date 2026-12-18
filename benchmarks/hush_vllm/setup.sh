#!/bin/bash
# Run from the independent comparison directory on the M5 Pro Mac mini.
set -euo pipefail
umask 077

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ||
      $(/usr/sbin/sysctl -n machdep.cpu.brand_string) != "Apple M5 Pro" ]]; then
    echo "This comparison requires a native macOS arm64 shell on Apple M5 Pro." >&2
    exit 1
fi

root=$(pwd -P)
[[ "$root" == /Users/johankoi/Documents/* ]] || { echo 'Use a directory under Documents.' >&2; exit 1; }
tools="$root/toolchain"
venv="$root/.venv"
if [[ -L "$tools" || -L "$venv" ]]; then
    echo "Use a comparison directory with local toolchain and .venv directories." >&2
    exit 1
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX UV_INDEX_URL UV_EXTRA_INDEX_URL UV_INDEX
export HOME="$tools/home" TMPDIR="$tools/tmp" TMP="$tools/tmp" TEMP="$tools/tmp"
export XDG_CACHE_HOME="$tools/cache" XDG_CONFIG_HOME="$tools/config" XDG_DATA_HOME="$tools/data"
export CLANG_MODULE_CACHE_PATH="$tools/cache/clang" CCACHE_DISABLE=1 VLLM_DISABLE_SCCACHE=1
export UV_CACHE_DIR="$tools/cache/uv" UV_PYTHON_INSTALL_DIR="$tools/python" UV_NO_CONFIG=1
export UV_PYTHON_BIN_DIR="$tools/bin" UV_DEFAULT_INDEX=https://pypi.org/simple
export PIP_CACHE_DIR="$tools/cache/pip" TORCH_HOME="$tools/cache/torch" HF_HOME="$tools/cache/hf"
export VLLM_CACHE_ROOT="$tools/cache/vllm" VLLM_CONFIG_ROOT="$tools/config/vllm"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONNOUSERSITE=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$tools/bin"
export PATH="$venv/bin:$tools/bin:/usr/bin:/bin:/usr/sbin:/sbin"
CC=$(xcrun --find clang)
CXX=$(xcrun --find clang++)
SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
export CC CXX SDKROOT
"$CXX" --version

fetch_https() {
    /usr/bin/curl --fail --silent --show-error --location --proto '=https' \
        --retry 3 --connect-timeout 20 --output "$2.part" "$1"
    mv -f "$2.part" "$2"
}
verify_sha256() {
    local digest
    digest=$(/usr/bin/shasum -a 256 "$1")
    if [[ ${digest%% *} != "$2" ]]; then
        echo "SHA-256 mismatch for $1" >&2
        exit 1
    fi
}

# Extract the pinned arm64 uv binary without relying on a system Python or pip.
uv="$tools/bin/uv"
wheel="$tools/uv-0.9.11-py3-none-macosx_11_0_arm64.whl"
if [[ ! -f "$wheel" ]]; then
    fetch_https "https://files.pythonhosted.org/packages/bf/f3/6b9fac39e5b65fa47dba872dcf171f1470490cd645343e8334f20f73885b/${wheel##*/}" "$wheel"
fi
verify_sha256 "$wheel" 48548a23fb5a103b8955dfafff7d79d21112b8e25ce5ff25e3468dc541b20e83
/usr/bin/unzip -p "$wheel" '*/scripts/uv' > "$uv.part"
chmod 700 "$uv.part"
mv -f "$uv.part" "$uv"
py="$venv/bin/python"
if [[ ! -e "$venv" ]]; then
    "$uv" venv --managed-python --python 3.11 "$venv"
fi
"$py" -I - "$venv" <<'PY'
import platform, sys
from pathlib import Path
if (sys.version_info[:2] != (3, 11) or platform.machine() != "arm64"
        or Path(sys.prefix).resolve() != Path(sys.argv[1]) or sys.prefix == sys.base_prefix):
    raise SystemExit("Expected an isolated Python 3.11 arm64 environment in .venv")
PY

# Check both the published digest and the hardcoded pin before extracting.
sha=496d15bb64ca0fe73adbc57a93b29f4671fa12404c09e0ba02f777bfe60af671
metadata="$tools/vllm-0.11.2.json"
archive="$tools/vllm-0.11.2.tar.gz"
fetch_https https://pypi.org/pypi/vllm/0.11.2/json "$metadata"
url=$("$py" -I - "$metadata" "$sha" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    metadata = json.load(f)
entry, = (item for item in metadata["urls"] if item["packagetype"] == "sdist")
if (entry["filename"] != "vllm-0.11.2.tar.gz" or entry["yanked"]
        or entry["digests"]["sha256"] != sys.argv[2]
        or not entry["url"].startswith("https://files.pythonhosted.org/packages/")):
    raise SystemExit("PyPI metadata does not match the pinned vLLM 0.11.2 source")
print(entry["url"])
PY
)
if [[ ! -f "$archive" ]]; then
    fetch_https "$url" "$archive"
fi
verify_sha256 "$archive" "$sha"
src=$(mktemp -d "$tools/vllm-0.11.2.XXXXXXXX")
tar -xzf "$archive" -C "$src" --strip-components=1

# PyPI hosts the Darwin wheels. Drop the Linux-only secondary index from the
# installation inputs and keep the verified source files themselves unchanged.
{
    cat "$src/requirements/common.txt"
    printf '\n'
    sed -e '/^--extra-index-url /d' -e '/^-r common.txt/d' \
        "$src/requirements/cpu.txt" "$src/requirements/cpu-build.txt"
} > "$tools/requirements-darwin.txt"

# Keep the same torch ABI when building the extension and importing it.
export VLLM_TARGET_DEVICE=cpu VLLM_VERSION_OVERRIDE=0.11.2 MAX_JOBS="${MAX_JOBS:-4}"
export VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$uv" pip install --python "$py" -r "$tools/requirements-darwin.txt" \
    'cmake>=3.26.1,<4' 'setuptools==80.9.0' 'setuptools-scm==9.2.2' 'wheel==0.45.1' \
    'torch==2.9.0' 'torchvision==0.24.0' 'torchaudio==2.9.0' 'transformers==4.57.3' \
    'onnx==1.19.1' 'onnxruntime==1.23.2' 'numpy==2.2.6'
# Apple Clang 21 rejects chained comparisons in two unused attention
# template assertions. Scope the diagnostic override to the vLLM build.
CXXFLAGS="-Wno-parentheses" "$uv" pip install --python "$py" --no-build-isolation --no-deps "$src"
"$uv" pip check --python "$py"
"$py" -I - <<'PY'
import numpy, onnx, onnxruntime, torch, vllm, vllm._C
from vllm.platforms import current_platform
if not current_platform.is_cpu() or "CPUExecutionProvider" not in onnxruntime.get_available_providers():
    raise SystemExit("Expected both vLLM and ONNX Runtime CPU support")
for package in (numpy, onnx, onnxruntime, torch, vllm):
    print(package.__name__, package.__version__)
PY
"$uv" pip freeze --python "$py" > "$tools/installed.txt"
