"""Run from run.sh. Keep all attempts, including unsuccessful engine imports."""

import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys


CODE = Path(__file__).resolve().parent
PRIMARY = ["voiceflow", "onnxruntime", "vllm"]
ENGINES = PRIMARY + ["torch"]
LABELS = {"voiceflow": "声流 HushPlan", "onnxruntime": "ONNX Runtime（CPUExecutionProvider）",
          "vllm": "vLLM（Hush 自定义模型）", "torch": "PyTorch（相同模型直接执行）"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    chip = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                                   text=True).strip()
    if chip != "Apple M5 Pro" or platform.machine() != "arm64":
        raise RuntimeError("requires native M5 Pro")
    sources = [*sorted(CODE.glob("*.py")), *sorted(CODE.glob("*.sh")), CODE / "bridge.mm"]
    paths = [Path(os.environ[k]) for k in ("HUSH_MODEL_BUNDLE", "A", "B")]
    paths.extend(Path("graph") / p for p in ("graph.bin", "graph.json", "hush-step.onnx"))
    paths.append(Path("libvoiceflow_bench.dylib"))
    return dict(chip=chip, macos=platform.mac_ver()[0], python=platform.python_version(),
                packages={k: version(k) for k in ("vllm", "torch", "onnx", "onnxruntime", "numpy")},
                sha256={p.name: digest(p) for p in paths + sources},
                hop_ms=10, deadline_ms=30, warmup=32, precision="float32", device="cpu")


def launch(engine, n, round_id, mode):
    reference = Path(f"reference-{mode}-{n}.npz")
    name = f"{mode}-{n}-{round_id}-{engine}"
    output = Path(name + ".json")
    log = Path(name + ".log")
    print(name, flush=True)
    with log.open("w") as stream:
        try:
            process = subprocess.run(
                [sys.executable, str(CODE / "trial.py"), engine, str(n), str(reference),
                 str(output), mode], stdout=stream, stderr=subprocess.STDOUT,
                timeout=300, check=False)
        except subprocess.TimeoutExpired:
            return dict(engine=engine, streams=n, round=round_id, failure="timeout", log=log.name)
    data = json.loads(output.read_text()) if output.exists() else {}
    data.update(engine=engine, streams=n, round=round_id)
    if process.returncode or (engine == "scalar" and not reference.exists()) or (
            engine != "scalar" and not data.get("accuracy_passed")):
        data.update(failure=f"trial failed (exit {process.returncode})", log=log.name)
        print(log.read_text(errors="replace")[-1800:], file=sys.stderr)
    return data


def report(meta, trials, sizes):
    title = ["# Hush 逐帧对照", "",
             f"{meta['chip']}，macOS {meta['macos']}。CPU FP32，每 10 ms 一批，软件预算 30 ms。",
             f"vLLM {meta['packages']['vllm']}，PyTorch {meta['packages']['torch']}，"
             f"ONNX Runtime {meta['packages']['onnxruntime']}。", "",
             "每组 3 轮。耗时取轮次中位数，按时率取最低一轮，回退与缺失为三轮合计。",
             "多路同步交付，同一批内共享就绪时间。CPU 以进程总耗时除以各路输入音频秒数之和。", "",
             "| 路数 | 执行方式 | 每批均值 µs | 每批 P99 µs | CPU ms/音频秒 | 就绪 P99 ms | 最低按时率 | 回退帧 | 缺失样本 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    checks = ["", "## 数值与引擎核验", "",
              "每帧对照通用 CPU 图和独立的完整 Hush 处理流程。以下为各路、各轮最大绝对误差。",
              "", "| 方式 | 掩码 | 滤波系数 | 历史帧 | GRU 状态 | 重建音频 | 主讲保护后 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n in sizes:
        group = [t for t in trials if t["streams"] == n]
        if len({(r["features_sha256"], r["samples_per_stream"], r["ticks"]) for r in group}) != 1:
            raise RuntimeError("inputs not identical across trials")
        for name in ENGINES:
            rows = [r for r in group if r["engine"] == name]
            if sorted(r["round"] for r in rows) != [1, 2, 3]:
                raise RuntimeError("incomplete series")
            def values(key):
                return [r[key] for r in rows]
            fields = [str(n), LABELS[name]]
            fields.extend(f"{median(values(k)):.2f}" for k in
                          ("graph_batch_mean_us", "graph_batch_p99_us",
                           "cpu_ms_per_audio_second", "ready_p99_ms"))
            fields.extend([f"{min(values('on_time_percent')):.3f}%",
                           str(sum(values("fallback_frames"))), str(sum(values("missing_samples")))])
            title.append("| " + " | ".join(fields) + " |")
    for name in ENGINES:
        rows = [r for r in trials if r["engine"] == name]
        errors = [max(r["max_abs"][k] for r in rows)
                  for k in ("mask", "coefs", "history", "gru", "raw", "wet")]
        checks.append("| " + LABELS[name] + " | " + " | ".join(f"{x:.3g}" for x in errors) + " |")
    counts = [r["vllm"] for r in trials if r["engine"] == "vllm"]
    checks.extend(["", f"vLLM 使用 `{counts[0]['scheduler']}`，经 LLM.encode 提交 "
                   f"{sum(c['encode_calls'] for c in counts)} 批，模型处理 "
                   f"{sum(c['scheduled_rows'] for c in counts)} 路帧，前缀缓存命中为零。", "",
                   "vLLM 使用自定义 Hush 模型。PyTorch 直接执行组供估算引擎集成开销。"
                   "多路时声流和 ONNX Runtime 按路执行，vLLM 和 PyTorch 允许合批。"
                   "本次测量包含统一驱动和软件播放线程，无法代表麦克风到扬声器的设备延迟。"])
    return "\n".join(title + checks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="64 steps, correctness only")
    parser.add_argument("--streams", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8])
    args = parser.parse_args()
    sizes = sorted(set(args.streams))
    mode = "smoke" if args.smoke else "paced"
    meta = environment()
    trials = []
    failed = False
    for n in sizes:
        reference = launch("scalar", n, 0, mode)
        if "failure" in reference:
            trials.append(reference)
            failed = True
            continue
        for index in range(1 if args.smoke else 3):
            # Each primary engine occupies each position once. The direct
            # PyTorch control gets its own process after the triplet.
            for name in PRIMARY[index:] + PRIMARY[:index] + ["torch"]:
                row = launch(name, n, index + 1, mode)
                trials.append(row)
                failed |= "failure" in row
            if any("failure" in r for r in trials if r["streams"] == n):
                break
    target = Path("smoke.json.gz" if args.smoke else "trials.json.gz")
    with gzip.open(target, "wt", encoding="utf-8") as f:
        json.dump(dict(environment=meta, mode=mode, streams=sizes, trials=trials),
                  f, ensure_ascii=False, allow_nan=False)
    if failed:
        raise SystemExit(f"Incomplete comparison. See {target} and individual logs.")
    if args.smoke:
        print("64-step accuracy checks passed. No performance claim.")
    else:
        text = report(meta, trials, sizes)
        Path("report.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
