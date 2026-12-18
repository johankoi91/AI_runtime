"""Create a standalone VoiceFlow Core source ZIP from the core CMake targets."""
import argparse
import hashlib
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "VoiceFlowCore/"
CLIENTS = {
    "examples/voiceflow_core.cpp",
    "tests/voice_runtime_tests.cpp",
    "tests/compute_scheduler_tests.cpp",
    "tests/device_scheduler_tests.cpp",
}
INCLUDE = re.compile(r'^\s*#\s*include\s*["<](runtime/[\w./-]+\.h)[">]', re.MULTILINE)

README = """# 声流 Runtime 独立核心

本包包含实时语音分帧、有界队列、按时交付、计算调度、并发准入和基础 CPU 算子。
示例使用内存中的 250 个样本和一个增益节点，排尾后应收到长度为 160 和 90 的两段音频。

## 构建与测试

在 Apple M5 Pro Mac mini 上准备 CMake 3.20 或更高版本和支持 C++20 的 Xcode 命令行工具。
解压后进入 VoiceFlowCore 目录，先校验随包文件，再在独立目录构建。

~~~sh
shasum -a 256 -c SHA256SUMS
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
./build/bin/voiceflow_example
~~~

CTest 包含流式会话与准入测试、计算调度器、四路径任务调度测试和最小示例。
校验清单覆盖除清单自身外的所有随包文件。校验时请保持文件名称和内容不变。

## 接入

先读 examples/voiceflow_core.cpp 和 include/runtime/voice_runtime.h。
在已有 CMake 工程中通过 add_subdirectory 引入本目录，链接 VoiceFlow::Core。
每路单独维护历史，输入采用 16 kHz 单声道 Float32，每步 160 个样本。
到期未就绪默认交付静音。选择对齐原声回退时，请确认业务允许保留背景内容。
"""


def core_cmake():
    text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    boundary = re.search(
        r"(?m)^[ \t]*if\s*\(\s*VOICEFLOW_CORE_ONLY\s*\)\s*return\s*\(\s*\)\s*endif\s*\(\s*\)",
        text,
    )
    if not boundary:
        raise ValueError("未找到独立核心的 CMake 结束标记")
    core = text[:boundary.end()]
    # Rebuild the short project preamble so unrelated top-level cache options
    # and absolute defaults never become part of the standalone project.
    minimum = re.search(r"(?m)^cmake_minimum_required\s*\([^)]+\)", core)
    threads = re.search(r"(?m)^find_package\s*\(\s*Threads\s+REQUIRED\s*\)", core)
    if not minimum or not threads:
        raise ValueError("无法识别核心工程的 CMake 前置配置")
    body = core[threads.start():]
    body = re.sub(r"(?m)^[ \t]*#[^\n]*\n", "", body)
    return (minimum.group() + "\nproject(VoiceFlowCore LANGUAGES CXX)\n"
            'option(VOICEFLOW_CORE_ONLY "Build VoiceFlow Core" ON)\n\n' + body + "\n")


def collect():
    cmake = core_cmake()
    files = {"CMakeLists.txt": cmake.encode("utf-8"), "README.md": README.encode("utf-8")}
    # Keep only the core object library, one example and the core test
    # translation units. Also retain headers explicitly installed by CMake.
    library = re.search(r"add_library\s*\(\s*voiceflow_objects\s+OBJECT\s+([^)]+)\)", cmake)
    if not library:
        raise ValueError("找不到 voiceflow_objects 源码列表")
    sources = set(library[1].split())
    if not sources or not all(re.fullmatch(r"src/(?:backend/|kernels/cpu/)?[\w-]+\.cpp", p)
                              for p in sources):
        raise ValueError("无法识别核心源码路径")
    if set(re.findall(r"\b(?:src|tests|examples)/[\w./-]+\.cpp\b", cmake)) != sources | CLIENTS:
        raise ValueError("核心构建目标与交付范围不一致")
    todo = sources | CLIENTS | set(re.findall(r"\binclude/runtime/[\w./-]+\.h\b", cmake))
    while todo:
        name = todo.pop()
        if name in files:
            continue
        path = ROOT / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError(f"源码必须是仓库内的普通文件，路径为 {name}")
        data = path.read_bytes()
        files[name] = data
        todo.update("include/" + dep for dep in INCLUDE.findall(data.decode("utf-8")))
    manifest = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
                       for name in sorted(files))
    files["SHA256SUMS"] = manifest.encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="新的 ZIP 文件路径")
    dst = parser.parse_args().output
    if dst.suffix.lower() != ".zip":
        parser.error("输出文件名应以 .zip 结尾")
    files = collect()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects an earlier delivery. Fixed entry metadata
    # excludes local usernames, directory names and source modification times.
    with zipfile.ZipFile(dst, "x") as archive:
        for name in sorted(files):
            entry = zipfile.ZipInfo(PREFIX + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(dst)


if __name__ == "__main__":
    main()
