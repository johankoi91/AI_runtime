"""Offline two-model benchmark. All timing and inference happen on the executing Mac."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODES = ("alone", "background", "unlimited", "fixed", "adaptive")
HOP_US = 10000


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


class Gate:
    """Issue one entire ASR job at a time. Never cancel work already submitted."""
    def __init__(self, policy, fixed_ms=250):
        self.policy = policy
        self.interval = fixed_ms if policy == "fixed" else 0
        self.history = deque(maxlen=10)
        self.changes = [{"at_ms": 0, "interval_ms": self.interval}]

    def observe(self, cost_us, at_ms):
        if self.policy != "adaptive":
            return
        self.history.append(cost_us)
        if len(self.history) < self.history.maxlen:
            return
        tail = percentile(self.history, 0.9)
        # A burst raises the guard immediately. Require a quiet window to reopen.
        target = self.interval
        if cost_us > HOP_US or tail >= 9500:
            target = 400
        elif tail >= 8000:
            target = 250
        elif tail < 7000:
            target = 0
        if target != self.interval:
            self.interval = target
            self.changes.append({"at_ms": round(at_ms, 3), "interval_ms": target})


def read_ticks(pipe, ticks, peak, gate, t0, rows, outcome):
    try:
        for i in range(ticks):
            parts = pipe.readline().split()
            active = peak if ticks // 3 <= i < 2 * ticks // 3 else 1
            if parts[:2] != ["TICK", str(i)] or len(parts) != 2 + active:
                raise ValueError("invalid foreground event %d" % i)
            row = [int(s) - i * HOP_US for s in parts[2:]]
            if min(row) < 0 or row != sorted(row):
                raise ValueError("non-monotone timestamps")
            rows.append(row)
            gate.observe(row[-1], (time.monotonic() - t0) * 1000)
        end = pipe.readline().split()
        if len(end) != 2 or end[0] != "END" or len(end[1]) != 16:
            raise ValueError("missing foreground checksum")
        outcome["hash"] = end[1]
    except Exception as exc:
        outcome["error"] = exc
        pipe.close()


def run_trial(args, policy, trial, infer, reference, wavs):
    gate = Gate(policy, args.fixed_ms)
    duration = args.ticks / 100
    rows, jobs, outcome = [], [], {}
    child = None
    try:
        if policy != "background":
            child = subprocess.Popen(
                [str(args.foreground.resolve()), str(args.bundle), *map(str, wavs),
                 str(args.ticks), str(args.peak_streams)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            if child.stdout.readline().strip() != "READY":
                raise RuntimeError("Hush initialization failed")
            child.stdin.write("GO\n")
            child.stdin.flush()
            if child.stdout.readline().strip() != "START":
                raise RuntimeError("missing Hush clock")
        t0 = time.monotonic()
        if child:
            reader = threading.Thread(target=read_ticks, args=(
                child.stdout, args.ticks, args.peak_streams, gate, t0, rows, outcome))
            reader.start()
        last_start = -float("inf")
        while policy != "alone":
            start = time.monotonic()
            if start >= t0 + duration or "error" in outcome:
                break
            wait = last_start + gate.interval / 1000 - start
            if wait > 0:
                time.sleep(min(wait, 0.005, t0 + duration - start))
                continue
            i = len(jobs)
            last_start = start
            text = infer(i % 2)
            finish = time.monotonic()
            jobs.append(dict(id=i, start_ms=(start-t0)*1000, end_ms=(finish-t0)*1000,
                             valid=bool(text) and text == reference[i % 2]))
        if child:
            reader.join(timeout=duration * 6 + 15)
            if reader.is_alive():
                raise TimeoutError("foreground stream stalled")
            if "error" in outcome:
                raise outcome["error"]
            if child.wait(timeout=10):
                raise RuntimeError("foreground worker exited unsuccessfully")
    finally:
        if child:
            if child.poll() is None:
                child.kill()
                child.wait()
            child.stdin.close()
            child.stdout.close()

    wall_ms = args.ticks * 10
    ends = [j["end_ms"] for j in jobs if j["end_ms"] <= wall_ms and j["valid"]]
    boundaries = [0, *ends, wall_ms]
    stalls = max(b-a for a, b in zip(boundaries, boundaries[1:]))
    lat = [x for row in rows for x in row]
    return dict(policy=policy, round=trial, latency_us=rows, jobs=jobs, hash=outcome.get("hash"),
                frames=len(lat), missed=sum(x > HOP_US for x in lat),
                p99_ms=percentile(lat, .99)/1000 if lat else None,
                completed=len(ends), stalls_ms=round(stalls, 3) if policy != "alone" else 0,
                gates=gate.changes, invalid=sum(not j["valid"] for j in jobs))


def measure(args):
    os.environ.update(HF_HUB_OFFLINE="1", HUSH_TRACE_ENABLED="0")
    if not args.whisper or not (args.whisper / "config.json").is_file():
        raise ValueError("supply a local Whisper Tiny directory with --whisper")
    device = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if device != args.device:
        raise RuntimeError("expected %s, found %s" % (args.device, device))
    import mlx.core as mx
    import mlx_whisper
    import numpy as np
    os.environ["MEETING_QOS"] = args.qos
    if mx.default_device() != mx.gpu:
        raise RuntimeError("MLX GPU unavailable")
    wavs = [args.audio / ("hush-demo-" + name + ".wav") for name in ("target", "background")]
    pcm = []
    for path in wavs:
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise ValueError("expected mono PCM16 at 16 kHz")
            pcm.append(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)/32768)

    def infer(idx):
        return mlx_whisper.transcribe(
            pcm[idx], path_or_hf_repo=str(args.whisper.resolve()), language="zh",
            temperature=0.0, condition_on_previous_text=False, verbose=None)["text"].strip()

    reference = [infer(i) for i in range(2)]
    if not all(reference) or reference[0] == reference[1]:
        raise ValueError("unusable ASR reference")
    data = dict(device=device, qos=args.qos, fixed_ms=args.fixed_ms,
                os=platform.mac_ver()[0], model="Whisper Tiny",
                asr_device=str(mx.default_device()), ticks=args.ticks, peak_streams=args.peak_streams,
                rounds=args.rounds, reference_sha256=[
                    hashlib.sha256(s.encode()).hexdigest() for s in reference],
                clip_samples=list(map(len, pcm)), runs=[])
    print(device, data["asr_device"], data["clip_samples"], "ready", flush=True)
    order = list(args.policies)
    random.Random(20261215).shuffle(order)
    hashes = set()
    for i in range(args.rounds):
        for policy in order:
            result = run_trial(args, policy, i+1, infer, reference, wavs)
            if result["hash"]:
                hashes.add(result["hash"])
            if len(hashes) > 1:
                raise RuntimeError("Hush output changed across strategies")
            data["runs"].append(result)
            print(i+1, policy, "misses", result["missed"], "/", result["frames"],
                  "P99", result["p99_ms"], "ASR", result["completed"],
                  "invalid", result["invalid"], flush=True)
        order.reverse()
        if i % 2:
            order = order[1:] + order[:1]
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticks", type=int, default=600)
    p.add_argument("--peak-streams", type=int, default=5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--foreground", type=Path, default=ROOT/"build-app/bin/meeting_foreground")
    p.add_argument("--bundle", type=Path, default=ROOT/"build-app/models/hush-real-model.tar.gz")
    p.add_argument("--whisper", type=Path)
    p.add_argument("--audio", type=Path, default=ROOT/"apps/resources")
    p.add_argument("--device", default="Apple M5 Pro")
    p.add_argument("--qos", choices=["default", "user-initiated"], default="default")
    p.add_argument("--fixed-ms", type=int, default=250)
    p.add_argument("--policies", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--output", type=Path, default=Path("meeting-results.json"))
    p.add_argument("--render", type=Path, help="Render an existing measurement JSON, without inference")
    args = p.parse_args()
    if args.render:
        if args.output.suffix != ".html":
            p.error("use --output FILE.html with --render")
        template = Path(__file__).with_name("meeting_replay.html").read_text()
        payload = json.dumps(json.loads(args.render.read_text()), ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
        args.output.write_text(template.replace("__REPORT_JSON__", payload))
    else:
        if not (120 <= args.ticks <= 6000 and 1 <= args.peak_streams <= 8 and 1 <= args.rounds <= 20):
            p.error("expected 120–6000 ticks, 1–8 streams and 1–20 rounds")
        if not 1 <= args.fixed_ms <= 10000 or len(set(args.policies)) != len(args.policies):
            p.error("use 1–10000 ms and distinct policies")
        args.output.write_text(json.dumps(measure(args), ensure_ascii=False, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
