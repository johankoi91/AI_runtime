"""Validate a saved M5 Pro run and render a portable, network-free replay."""
import argparse
import array
import base64
import json
import math
import statistics
import sys
import wave
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read_audio(directory, data):
    audio = {}
    peaks = {}
    tracks = {}
    for name in ("reference", "mix", "model", "enhanced", "delivered"):
        path = directory / (name + ".wav")
        with wave.open(str(path)) as wav:
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2),
                    "expected 16kHz mono PCM16")
            samples = array.array("h", wav.readframes(wav.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        require(len(samples) == data["samples"], "unequal track lengths")
        tracks[name] = samples
        peaks[name] = [round(max(map(abs, samples[i:i+160]))/32768, 5)
                       for i in range(0, len(samples), 160)]
        audio[name] = "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()
    return tracks, audio, peaks


def inspect_run(run, samples):
    frames = run["frames"]
    require(len(frames) == math.ceil(samples / 160), "incomplete trace")
    require(run["high_water"] <= run["capacity"], "queue limit exceeded")
    for i, f in enumerate(frames):
        require((f["i"], f["sample"], f["valid"], f["t_ms"]) ==
                (i, 160*i, min(160, samples-160*i), 10*i), "bad PCM timeline")
        require(f["stream"] == 1 and f["epoch"] == 1, "unexpected epoch or stream")
        require(f["status"] in ("enhanced", "fallback", "missing"), "unknown status")
        require(0 <= f["queue"] <= run["high_water"], "bad queue depth")
        require(f["enqueued_ms"] <= f["start_ms"] <= f["ready_ms"], "bad clock order")
        require(abs(f["ready_ms"] - f["t_ms"] - f["latency_ms"]) < .001, "bad latency")
        require(f["deadline_ms"] == f["t_ms"] + run["budget_ms"], "bad deadline")
        require(f["consume_ms"] >= f["deadline_ms"] - .001, "early consumption")
        if f["status"] == "enhanced":
            require(f["ready_ms"] <= f["deadline_ms"] + .001, "late audio was replayed")
        expected = "metal" if run["name"] != "cpu" and f["metal_ms"] < f["cpu_ms"] else "cpu"
        require(f["path"] == expected, "inconsistent execution route")
    latency = sorted(f["latency_ms"] for f in frames)
    counts = {name: sum(f["status"] == name for f in frames)
              for name in ("enhanced", "fallback", "missing")}
    return dict(**counts, total=len(frames), metal=sum(f["path"] == "metal" for f in frames),
                p99_ms=round(latency[math.ceil(.99*len(frames))-1], 3),
                coverage=round(100*counts["enhanced"]/len(frames), 3), peak_queue=run["high_water"],
                background=run["background_completed"], max_error=run["max_error"],
                peak_mib=round(max(f["memory_mib"] for f in frames), 2))


def recovery_points(frames):
    points = []
    for f in frames:
        if not f["inject_ms"]:
            continue
        # The injection ends before the worker makes this result available.
        # ready_ms incorporates the remaining dispatch overhead, so measure
        # against that observed boundary, not the requested sleep duration.
        release = f["ready_ms"]
        idx = next((i for i in range(f["i"]+1, len(frames)-9)
                    if frames[i]["deadline_ms"] >= release and
                    all(x["status"] == "enhanced" for x in frames[i:i+10])), None)
        points.append(dict(frame=f["i"], injected_ms=f["inject_ms"], first_stable=idx,
                           recovery_ms=None if idx is None else round(frames[idx]["deadline_ms"]-release, 3)))
    return points


def inspect_audio(data, tracks, summary):
    runs = {r["name"]: r for r in data["runs"]}
    require(len(data["runs"]) == 3 and set(runs) == {"cpu", "adaptive", "overload"}, "bad scenario list")
    for name, run in runs.items():
        summary[name] = inspect_run(run, data["samples"])
    overload = runs["overload"]
    for f in overload["frames"]:
        start = f["sample"]
        interval = slice(start, start+f["valid"])
        track = "enhanced" if f["status"] == "enhanced" else "mix"
        require(tracks["delivered"][interval] == tracks[track][interval], "wrong audio at deadline")
    points = recovery_points(overload["frames"])
    summary["recovery"] = points
    # Fixed time alignment, zero-mean scale-invariant distortion ratio.
    ref = tracks["reference"]
    mid = statistics.mean(ref)
    centered = [v - mid for v in ref]
    energy = sum(x*x for x in centered)
    require(energy > 0, "silent reference")
    quality = {}
    for key in ("mix", "model", "enhanced", "delivered"):
        mid = statistics.mean(tracks[key])
        signal = [v - mid for v in tracks[key]]
        scale = sum(x*y for x,y in zip(centered, signal)) / energy
        residual = sum((x*scale-y)**2 for x,y in zip(centered, signal))
        quality[key] = round(10*math.log10(max(scale*scale*energy,1e-12)/max(residual,1e-12)),2)
    summary["si_sdr_db"] = data["si_sdr_db"] = quality
    n = summary["cpu"]["total"]
    complete = all(summary[k]["missing"] == 0 and not r["dropped"] for k,r in runs.items())
    recovered = ([p["injected_ms"] for p in points] == [40,80] and
                 all(p["first_stable"] is not None and
                     overload["frames"][p["frame"]]["status"] == "fallback" for p in points))
    matches = all(0 <= r["max_error"] <= 5e-5 for r in runs.values())
    routes = {f["path"] for f in runs["adaptive"]["frames"]}
    return [
        dict(id="T05", name="定时交付与五轨对齐", ok=complete,
             detail=f'每组 {n} 帧，每轨 {data["samples"]} 个样本。逐帧核对实交 PCM、原声与增强音，禁止补播迟到帧。'),
        dict(id="T06", name="有限过载与恢复", ok=recovered and complete,
             detail="。".join(f'{p["injected_ms"]} ms 停顿后，从第 {p["first_stable"]} 帧开始连续 10 帧按时增强'
                              for p in points) + f'。峰值 {overload["high_water"]}/{overload["capacity"]}。'),
        dict(id="T09", name="同会话动态切换", ok=matches and routes == {"cpu","metal"},
             detail=f'动态组 {summary["adaptive"]["metal"]} 帧走 Metal。与固定 CPU 增强输出最大绝对差 '
                    f'{max(r["max_error"] for r in runs.values()):.3g}，门槛 5×10⁻⁵。')]


def hardware_observations(directory):
    """Independent captures, never inferred from the audio run or the current device."""
    gpu = json.loads((directory/"gpu-replay.json").read_text())
    trace = json.loads((directory/"ane-evidence.json").read_text())["xctrace"]
    rows = {r["label"]: r["neural_accelerator_utilization_pct"] for r in gpu["counters_ui"]["rows"]}
    shader, mpp = rows["VoiceFlow.Shader (2)"], rows["VoiceFlow.TensorOps (2)"]
    require(gpu["device"] == "Apple M5 Pro" and 0 <= shader <= 100 and 0 <= mpp <= 100,
            "invalid GPU replay")
    require(trace["depth"] == 1 and trace["metadata_pid_matches"] and trace["metadata_timing_matches"]
            and not trace["warnings"] and not trace["unassigned_predictions"], "invalid ANE capture")
    counts = trace["by_configuration"]
    return [
        dict(name="GPU Neural Accelerator", state="独立回放",
             detail=f'Xcode 逐编码器采样，1024 阶矩阵乘法的利用率为 TensorOps {mpp:.2f}%，普通 Shader {shader:.2f}%。仅代表该次回放。'),
        dict(name="独立 ANE", state="硬件事件",
             detail=f'真实 Hush 单层卷积权重，32 步合成输入。允许 ANE、自动、仅 CPU、空闲分别观测到 '
                    f'{counts["cpuAndNeuralEngine"]}、{counts["all"]}、{counts["cpuOnly"]}、{counts["idle"]} 个硬件预测事件。')]


def diagnostic(directory, summary, evidence=None):
    probe = json.loads((directory/"metal.json").read_text())
    require(probe["device"] == "Apple M5 Pro", "wrong probe device")
    hw = []
    for path, io, label in (("accelerate","host","CPU · Accelerate"),
                            ("shader","shared","GPU · Metal Shader"),
                            ("tensorops","shared","Metal 4 · TensorOps")):
        stats = {}
        for condition in ("idle","small","large"):
            values = [row["median_us"] for b in probe["blocks"] if b["condition"] == condition
                      for row in b["rows"] if row["path"] == path and row["n"] == 1024 and row["io"] == io
                      and row["correct"]]
            if len(values)==2:
                stats[condition] = round(statistics.mean(values), 2)
        summary[path] = stats
        text = "1024 阶方阵，空闲、小工作集、大工作集下的耗时（μs）为 " + " / ".join(
            str(stats.get(c,"—")) for c in ("idle","small","large")) + "。"
        if path == "tensorops":
            text += "已核对数值。此耗时测试未采集专用单元计数器。"
        hw.append(dict(name=label,state="已测" if len(stats)==3 else "缺数据",detail=text))
    if evidence:
        hw.extend(hardware_observations(evidence))
    paired = probe.get("policy_trials", [])
    require(len(paired) == 30 and all(r[m]["correct"] for r in paired for m in ("shape_only","context")),
            "pressure policy experiment incomplete")
    pair_stats = {m:round(sum(r[m]["median_us"] for r in paired),2) for m in ("shape_only", "context")}
    changed = [r for r in paired if r["shape_only"]["path"] != r["context"]["path"]]
    pair_stats["changed"] = len(changed)
    pair_stats["won"] = sum(r["context"]["median_us"] < r["shape_only"]["median_us"] for r in changed)
    summary["pressure_pairs"] = pair_stats
    hw.append(dict(name="工作集和数据驻留感知选路",state="30 组对照",
                   detail=f'先校准再换输入。相比只按尺寸选路，已知压力和驻留方式使 {len(changed)} 组改变路径，其中 {pair_stats["won"]} 组耗时更低。压力类型由测试程序给出。'))
    counters = json.loads((directory/"counters.json").read_text())
    exported = [c for group in counters["counter_sets"] for c in group.get("counters", [])]
    summary["counter_names"] = exported
    hw.append(dict(name="Metal 公开计数器", state="接口枚举",
                   detail="本机返回 " + (", ".join(exported) or "空列表") +
                          "。GPU 时间戳无法区分普通着色器与神经网络加速单元。"))
    core_ok = True
    compensated_ok = True
    for steps in (1,32):
        doc = json.loads((directory/f"coreml-{steps}.json").read_text())
        rows = {r["configuration"]:r for r in doc["results"]}
        cpu = rows["cpuOnly"]
        neural = rows["cpuAndNeuralEngine"]
        layers = neural.get("compute_plan",{}).get("layers",[])
        pref = layers[0].get("preferred","未知") if layers else "未知"
        summary[f"coreml_{steps}"] = {k:{field:r.get(field) for field in
                    ("status","max_abs_error","p50_us","violations")} for k,r in rows.items()}
        core_ok &= doc["passed"]
        alt = doc["compensated"]
        require(alt["atol"] == doc["atol"] == .003 and alt["rtol"] == doc["rtol"] == .005,
                "Core ML tolerances changed")
        compensated_ok &= (alt["passed"] and len(alt["results"]) == 3 and
                           all(r.get("violations") == 0 for r in alt["results"]))
        summary[f"compensated_{steps}"] = {r["configuration"]:{field:r.get(field) for field in
                    ("status","max_abs_error","p50_us","violations")} for r in alt["results"]}
        candidate = summary[f"compensated_{steps}"].get("cpuAndNeuralEngine", {})
        hw.append(dict(name=f"精度补偿 · {steps} 步 Hush 卷积",state="数值通过" if alt["passed"] else "未通过",
                       detail=f'允许 ANE 时超差 {candidate.get("violations","—")} 项，耗时中位数 {candidate.get("p50_us","—")} μs。计算量升至 36 倍，仅供验证。'))
        hw.append(dict(name=f"Core ML · {steps} 步 Hush 卷积",state="数值通过" if doc["passed"] else "禁止接入",
            detail=f'CPU / 允许 ANE 的中位耗时（μs）为 {cpu.get("p50_us","—")} / {neural.get("p50_us","—")}。'
                   f'计划偏好 {pref}，本次数值测试未采集硬件事件。允许 ANE 时超差 {neural.get("violations","—")} 项。'))
    hw.append(dict(name="压力测量边界",state="独立探针",
                   detail="使用 FP16 输入、FP32 输出，Accelerate 预先扩展输入。GPU 两种实现都用共享缓冲区。每种压力取两轮中位数的均值。工作集变化无法单独证明 DRAM 带宽因果。"))
    metal_ok = probe["status"] == "ok" and probe["tensorops_compiled"] and probe["shader_compiled"]
    return hw, [dict(id="T10a",name="Metal 4 与统一内存对照",ok=metal_ok,
                     detail="覆盖五种矩阵规模及空闲、小/大工作集，同时记录显式复制、共享缓冲和数值误差。"),
                dict(id="T10c",name="Core ML 精度补偿对照",ok=compensated_ok,
                     detail="单步与 32 步均使用原有输入、FP64 标量参考和同一误差门槛。补偿方案不进入实时链路。"),
                dict(id="T10b",name="Core ML 原始配置（保留负例）",ok=core_ok,
                     detail="真实 Hush 1×1 卷积权重与合成激活。按预设绝对及相对误差阈值检查，未通过的配置不得进入实时路径。")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--hardware-evidence", type=Path, help="include independent M5 Pro GPU and ANE captures")
    args = parser.parse_args()
    root = args.directory
    data = json.loads((root/"runs.json").read_text())
    require((data["device"],data["rate"],data["hop"])==("Apple M5 Pro",16000,160), "wrong device or format")
    tracks, data["audio"], data["audio_peaks"] = read_audio(root,data)
    summary = {}
    tests = json.loads((root/"tests.json").read_text())
    tests += inspect_audio(data,tracks,summary)
    tests.append(json.loads((root/"recovery.json").read_text()))
    data["hardware"], checks = diagnostic(root,summary,args.hardware_evidence)
    rtc = json.loads((root/"rtc-summary.json").read_text())
    bridge = json.loads((root/"rtc-tests.json").read_text())
    cases = json.loads((root/"quality.json").read_text())["cases"]
    require(len(cases)==10 and {r["main"] for r in cases}=={"A","B"}, "missing speaker tests")
    for name in ("A","B"):
        require({r["background_db"] for r in cases if r["main"]==name}=={None,-24,-18,-12,0},
                "missing level controls")
    summary["rtc"] = data["rtc"] = rtc
    data["quality_cases"] = cases
    audio_ok = all(r["guard_db"] > r["model_db"] and
                   (r["input_db"] is None or r["guard_db"] >= r["input_db"] - .5) for r in cases)
    rtc_ok = (rtc["ok"] and bridge["ok"] and rtc["sent_packets"] == rtc["received_packets"]
              and rtc["detected_gaps"] == 2 and rtc["speech_guard"]
              and rtc["enhanced"] + rtc["fallback"] == rtc["source_frames"])
    if rtc["capture"] == "agora_observer_fixture":
        observer = json.loads((root/"agora.json").read_text())
        rtc_ok &= observer["ok"] and observer["virtual_callbacks"] > 0
    checks.extend([dict(id="T11",name="主讲保护 · 十组对照",ok=audio_ok,
                        detail="角色互换，单人和四档混音。逐组优于未保护 Hush，混音相对输入不得下降超过 0.5 dB。仅验证样本保真，不代表说话人分离。"),
                   dict(id="T12",name="录音回调及本机 RTP 收发",ok=rtc_ok,
                        detail=f'发送 {rtc["sent_packets"]} 包，收到 {rtc["received_packets"]} 包，检测到 {rtc["detected_gaps"]} 个注入缺口。接收端对齐播放。未进入真实频道。')])
    data["tests"] = sorted(tests+checks,key=lambda x:x["id"])
    require([t["id"] for t in data["tests"]]==["T01","T02","T03","T04","T05","T06","T06b","T07","T08","T09","T10a","T10b","T10c","T11","T12"],"incomplete test suite")
    summary["checks"] = {r["id"]:r["ok"] for r in data["tests"]}
    page = Path(__file__).with_name("voiceflow_replay.html").read_text()
    require(page.count("__VOICEFLOW_JSON__")==1, "invalid replay template")
    payload = json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    (root/"replay.html").write_text(page.replace("__VOICEFLOW_JSON__",payload.replace("<",r"\u003c")))
    (root/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("Validation:",summary["checks"])
    if not all(t["ok"] for t in data["tests"] if t["id"] != "T10b"):
        raise SystemExit("One or more required checks failed. See the generated report.")
    if not summary["checks"]["T10b"]:
        print("Core ML accuracy gate failed. Candidate excluded from the audio chain.")


if __name__ == "__main__":
    main()
