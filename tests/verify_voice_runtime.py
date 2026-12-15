"""Verify raw results produced by VoiceRuntime, without any RTC or UI dependencies."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import wave


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(root):
    device = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    require(device == "Apple M5 Pro", "run measurements on the M5 Pro Mac mini")
    data = json.loads((root / "runs.json").read_text())
    require(data["device"] == device and data["hop"] == 160 and data["rate"] == 16000,
            "unexpected device or PCM format")
    summary = {"device": device, "os": platform.mac_ver()[0], "samples": data["samples"],
               "runs": {}, "checks": {}}
    signals = {}
    for name in ("mix", "enhanced", "delivered"):
        with wave.open(str(root / (name + ".wav"))) as audio:
            require((audio.getnframes(), audio.getnchannels(), audio.getframerate(),
                     audio.getsampwidth()) == (data["samples"], 1, 16000, 2), "bad WAV")
            signals[name] = audio.readframes(audio.getnframes())
    require([x["name"] for x in data["runs"]] == ["cpu", "adaptive", "overload"], "missing runs")
    for run in data["runs"]:
        name = run["name"]
        frames = run["frames"]
        require(len(frames) == math.ceil(data["samples"] / 160) == run["runtime_delivered"],
                "lost source interval")
        require(run["dropped"] == run["trace_dropped"] == 0, "queue or trace loss")
        require(run["high_water"] <= run["capacity"] and run["pipeline_delay"] == 1, "plan mismatch")
        require(0 <= run["max_error"] <= 5e-5, "backend mismatch")
        on_time = metal = 0
        for i, f in enumerate(frames):
            start = i * 160
            valid = min(160, data["samples"] - start)
            require(f["epoch"] == run["epoch"] and f["sample"] == start and f["valid"] == valid
                    and f["stream"] == frames[0]["stream"] and f["i"] == i, "timestamp discontinuity")
            require(f["enqueued_ms"] <= f["start_ms"] <= f["ready_ms"], "clock order")
            require(f["deadline_ms"] == i * 10 + run["budget_ms"] and
                    f["consume_ms"] >= f["deadline_ms"] - .001, "early delivery")
            require(f["status"] in ("fallback", "enhanced"), "unknown or missing output")
            if f["status"] == "enhanced":
                require(f["ready_ms"] <= f["deadline_ms"] + .001, "late replay")
                on_time += 1
            expected = "metal" if name != "cpu" and f["metal_ms"] < f["cpu_ms"] else "cpu"
            require(f["path"] == expected, "route does not match decision")
            metal += f["path"] == "metal"
            if name == "overload":
                interval = slice(start * 2, (start + valid) * 2)
                source = "enhanced" if f["status"] == "enhanced" else "mix"
                require(signals["delivered"][interval] == signals[source][interval], "misaligned PCM")
        if name == "overload":
            pauses = [f for f in frames if f["inject_ms"]]
            require([p["inject_ms"] for p in pauses] == [40, 80], "missing stall")
            for p in pauses:
                require(p["status"] == "fallback", "unexpected injected frame")
                require(any(all(f["status"] == "enhanced" for f in frames[i:i+10])
                            for i in range(p["i"] + 1, len(frames)-9)), "stream did not recover")
        latency = sorted(f["latency_ms"] for f in frames)
        summary["runs"][name] = dict(frames=len(frames), enhanced=on_time, fallback=len(frames)-on_time,
            p99_ms=round(latency[math.ceil(.99*len(latency))-1], 3), metal=metal,
            peak_queue=run["high_water"], trace_dropped=run["trace_dropped"],
            late_results=run["late_results"], background=run["background_completed"],
            max_abs_error=run["max_error"])
    require(len({r["background"] for r in summary["runs"].values()}) == 1, "unmatched workload")
    summary["checks"] = {"timeline": True, "route": True, "pcm_alignment": True, "recovery": True}
    summary["trace_sha256"] = hashlib.sha256((root / "runs.json").read_bytes()).hexdigest()
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path)
    main(p.parse_args().output_dir)
