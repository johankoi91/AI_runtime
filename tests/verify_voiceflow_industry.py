"""Verify rotating VoiceFlow / ONNX Runtime trials, preserving overloads and failed accuracy gates."""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

DIGESTS = ("input_sha256", "model_sha256", "enhanced_sha256")
EPSILON = 5e-5
HOP, RATE, PERIOD_MS, BUDGET_MS = 160, 16000, 10, 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "expected finite number")
    return value


def p99(values):
    return sorted(values)[math.ceil(0.99 * len(values)) - 1]


def inspect_stream(s, run, samples):
    frames = s["frames"]
    n = (samples + HOP - 1) // HOP
    require(s["submitted_samples"] == samples and len(frames) == n, "incomplete stream")
    require(s["trace_dropped"] == s["dropped"] == 0, "queue or trace loss")
    require(0 < s["high_water"] <= n + 1, "invalid queue depth")
    counts = collections.Counter()
    latencies = []
    last_ready = last_read = streak = max_streak = 0
    for i, f in enumerate(frames):
        start = i * HOP
        require((f["stream"], f["epoch"], f["sample"], f["valid"]) ==
                (s["id"], 2, start, min(HOP, samples-start)), "discontinuous sample timeline")
        status = f["status"]
        require(status in ("enhanced", "fallback", "missing") and f["pcm_ok"] is True,
                "invalid or misaligned delivery")
        require(f["inject_ms"] == 0, "unmatched injected stall")
        ready, read = number(f["ready_ms"]), number(f["consume_ms"])
        release = i * PERIOD_MS
        deadline = release + BUDGET_MS
        # Hush emits the previous frame with the next input. Only the final
        # output is flushed on the same tick as its own input.
        earliest = max(last_ready, release + (PERIOD_MS if i+1 < n else 0))
        require(ready >= earliest + f["inject_ms"] - .001 and
                read >= max(last_read, deadline) - .001, "invalid clock or stall duration")
        require(max(ready, read) <= run["wall_ms"] + 1, "measurement excludes delayed work")
        require(status != "enhanced" or ready <= deadline, "late result replayed")
        require(f["remaining_us"] is None and f["path"] == "cpu", "unexpected scheduler path")
        require(min(number(f["cpu_us"]), number(f["metal_us"])) > 0, "bad finish estimate")
        last_ready, last_read = ready, read
        streak = 0 if status == "enhanced" else streak + 1
        max_streak = max(max_streak, streak)
        counts[status] += 1
        counts["metal"] += f["path"] == "metal"
        latencies.append(ready - release)
    for key in ("enhanced", "fallback", "missing"):
        require(counts[key] == s[key], "delivery counters disagree with trace")
    quality = {k: number(s[k]) for k in ("input_db", "model_db", "enhanced_db", "delivered_db",
                                         "model_max_error", "max_error")}
    require(min(s["max_error"], s["model_max_error"]) >= 0, "negative absolute error")
    require(all(re.fullmatch("[0-9a-f]{64}", s[k]) for k in DIGESTS), "invalid PCM digest")
    summary = dict(id=s["id"], frames=n, high_water=s["high_water"], metal=counts["metal"],
                   enhanced=s["enhanced"], fallback=s["fallback"], missing=s["missing"],
                   enhanced_pct=round(100 * counts["enhanced"] / n, 4), p99_ms=p99(latencies),
                   recovery=[], max_unenhanced_streak=max_streak,
                   unenhanced_tail=streak, **quality, **{k: s[k] for k in DIGESTS})
    return summary, latencies





ENGINES = ["voiceflow", "ort_cpu", "ort_coreml"]
ROUNDS, WINDOW, WORKERS = 3, 12, 4
GRAPH_ERROR, P99_LIMIT = 2e-4, 25
STARTUP_METRICS = ("setup_ms", "warmup_ms", "warmup_cpu_ms")
GRAPH_METRICS = ("wall_ms", "wall_us_per_step", "p50_us", "p99_us", "mean_us", "cpu_us_per_step",
                 "cpu_ms_per_audio_s", "mask_error", "coefs_error")
PACED_METRICS = ("wall_ms", "cpu_ms_per_audio_s", "p99_ms", "max_stream_p99_ms", "enhanced_pct",
                 "min_stream_enhanced_pct", "fallback", "missing", "high_water", "model_max_error",
                 "max_error", "min_input_db", "min_model_db", "min_enhanced_db", "min_delivered_db")


def timing(row, audio_s):
    user, system, wall = (number(row[k]) for k in ("user_ms", "system_ms", "wall_ms"))
    require(min(user, system) >= 0 and user + system > 0 and wall > 0, "invalid process timing")
    return dict(user_ms=user, system_ms=system, wall_ms=wall, audio_s=audio_s,
                cpu_ms_per_audio_s=(user + system)/audio_s)


def graph(row, samples, frames):
    steps = frames + 1  # Hush needs an extra step to emit the delayed final output.
    duration = timing(row, samples/RATE)
    values = row["latency_us"]
    require(type(row["steps"]) is int and row["steps"] == len(values) == steps,
            "incomplete graph workload")
    require(all(number(v) > 0 for v in values) and math.fsum(values)/1000 <= duration["wall_ms"] + .001,
            "graph latency outside wall-time window")
    mask, coefs = number(row["mask_error"]), number(row["coefs_error"])
    require(min(mask, coefs) >= 0, "negative graph error")
    reasons = [key for key in ("mask_error", "coefs_error") if row[key] > GRAPH_ERROR]
    return dict(round=row["round"], engine=row["engine"], steps=steps, **duration,
                wall_us_per_step=duration["wall_ms"] * 1000 / steps,
                p50_us=median(values), p99_us=p99(values), mean_us=fmean(values),
                cpu_us_per_step=(duration["user_ms"] + duration["system_ms"]) * 1000 / steps,
                mask_error=mask, coefs_error=coefs, complete=True, passed=not reasons, reasons=reasons)


def gates(metrics):
    checks = dict(p99=metrics["p99_ms"] <= P99_LIMIT,
                  coverage=1000 * metrics["enhanced"] >= 999 * metrics["frames"],
                  missing=metrics["missing"] == 0,
                  model_accuracy=metrics["model_max_error"] <= EPSILON,
                  enhanced_accuracy=metrics["max_error"] <= EPSILON)
    return [k for k, ok in checks.items() if not ok]


def paced(row, samples, frames, sources):
    size = row["sessions"]
    require(row["scenario"] == "paced" and row["cpu_workers"] == WORKERS and
            type(size) is int and size in (1, 8), "changed paced workload")
    meta = {k: row[k] for k in ("round", "policy", "scenario", "sessions", "cpu_workers")}
    if "reason" in row:
        tick = row["accepted_ticks"]
        require(row["reason"] == "queue_full" and row["planned_ticks"] == frames and
                type(tick) is int and 0 <= tick < frames and not row.get("streams"),
                "invalid early stop")
        return dict(**meta, complete=False, passed=False, reason="queue_full", reasons=["queue_full"],
                    accepted_ticks=tick, planned_ticks=frames)

    result = dict(**meta, complete=True, **timing(row, size*samples/RATE))
    if any(k in row for k in STARTUP_METRICS):
        require(all(number(row[k]) > 0 for k in STARTUP_METRICS), "invalid startup cost")
        result.update({k: row[k] for k in STARTUP_METRICS})
    require(len(row["streams"]) == size and len({s["id"] for s in row["streams"]}) == size and
            len({s["input_sha256"] for s in row["streams"]}) == size,
            "missing or duplicated stream")
    streams, latencies, reasons = [], [], []
    # Each engine is inside the same CPU-scheduled callback. Warm-up is
    # followed by a stream reset before counting any of the measured steps.
    for index, stream in enumerate(row["streams"]):
        info, times = inspect_stream(stream, row, samples)
        require(info["high_water"] <= WINDOW, "capture capacity exceeded")
        source = info["input_sha256"], info["input_db"]
        require(sources.setdefault(index, source) == source, "changed foreground input")
        info["enhanced_pct"] = 100*info["enhanced"]/frames
        info["reasons"] = gates(info)
        info["passed"] = not info["reasons"]
        reasons.extend(f"stream_{index+1}_{r}" for r in info["reasons"])
        streams.append(info)
        latencies.extend(times)

    counts = {key: sum(s[key] for s in streams) for key in ("enhanced", "fallback", "missing")}
    result.update(frames=len(latencies), **counts, enhanced_pct=100*counts["enhanced"]/len(latencies),
                  p99_ms=p99(latencies), max_stream_p99_ms=max(s["p99_ms"] for s in streams),
                  min_stream_enhanced_pct=min(s["enhanced_pct"] for s in streams),
                  high_water=max(s["high_water"] for s in streams),
                  model_max_error=max(s["model_max_error"] for s in streams),
                  max_error=max(s["max_error"] for s in streams), streams=streams)
    for track in ("input_db", "model_db", "enhanced_db", "delivered_db"):
        result["min_" + track] = min(s[track] for s in streams)
    reasons = gates(result) + reasons
    result.update(passed=not reasons, reasons=reasons)
    return result


def aggregate(rows, keys):
    # Failed quality/latency trials keep their measured values. Incomplete
    # trials contribute no fake zeros, and cannot yield a three-round median.
    completed = [row for row in rows if row["complete"]]
    result = dict(completed=len(completed), passed_rounds=sum(row["passed"] for row in rows),
                  passed_all=all(row["passed"] for row in rows),
                  reasons=[row["reasons"] for row in rows])
    for key in keys:
        values = [r[key] for r in completed]
        result[key] = dict(median=median(values) if len(values) == ROUNDS else None,
                           min=min(values, default=None), max=max(values, default=None))
    return result


def verify(data):
    engines, samples = data["engines"], data["samples"]
    require(data["mode"] == "industry" and data["rounds"] == ROUNDS and
            engines in (ENGINES, ENGINES[:2]), "unexpected benchmark mode or engine list")
    require(type(samples) is int and samples > 0 and
            (data["hop"], data["rate"], data["capacity"], data["budget_ms"]) ==
            (HOP, RATE, WINDOW, BUDGET_MS), "input or deadline changed")
    require(all(isinstance(data[k], str) and data[k].strip() for k in ("device", "os", "ort_version")),
            "missing device or ORT version")
    order = [(i+1, engines[(i+j) % len(engines)]) for i in range(ROUNDS) for j in range(len(engines))]
    require([(g["round"], g["engine"]) for g in data["graphs"]] == order, "graph rotation changed")
    require(len(data["runs"]) == 2*len(order) and all(
        [(r["round"], r["policy"]) for r in data["runs"] if r["sessions"] == size] == order
        for size in (1, 8)), "paced rotation changed")
    features = data["graphs"][0]["features_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", features) and
            all(g["features_sha256"] == features for g in data["graphs"]), "graph input changed")
    n = (samples + HOP - 1) // HOP
    sources = {}
    graphs = [graph(g, samples, n) for g in data["graphs"]]
    runs = []
    for row in data["runs"]:
        try:
            runs.append(paced(row, samples, n, sources))
        except (TypeError, KeyError, ValueError) as exc:
            where = f'round {row["round"]} / {row["policy"]} / {row["sessions"]} sessions'
            raise ValueError(f"{where}: {exc}") from exc
    startup = any("setup_ms" in run for run in runs)
    require(all(("setup_ms" in r) == startup for r in runs if r["complete"]), "inconsistent setup reporting")
    paced_keys = PACED_METRICS + (STARTUP_METRICS if startup else ())
    totals = dict(graphs={}, paced={"1": {}, "8": {}})
    for engine in engines:
        totals["graphs"][engine] = aggregate([g for g in graphs if g["engine"] == engine], GRAPH_METRICS)
        for size in (1, 8):
            rows = [r for r in runs if r["policy"] == engine and r["sessions"] == size]
            totals["paced"][str(size)][engine] = aggregate(rows, paced_keys)
    meta = {k: data[k] for k in ("mode", "device", "os", "ort_version", "hop", "rate", "budget_ms",
                                 "capacity", "samples", "engines", "rounds")}
    return dict(**meta, features_sha256=features,
                thresholds=dict(graph_abs_error=GRAPH_ERROR, max_abs_error=EPSILON,
                p99_ms=P99_LIMIT, min_enhanced_pct=99.9, missing=0),
                graphs=graphs, runs=runs, aggregate=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    path = parser.parse_args().trace
    try:
        raw = path.read_bytes()
        if path.suffix == ".gz":
            raw = gzip.decompress(raw)
        report = verify(json.loads(raw))
    except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
        parser.error(str(exc))
    report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
