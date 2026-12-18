"""Recompute asynchronous Hush trial metrics from the recorded playout ledger."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re


MODES = ("adaptive", "cpu", "latency", "power", "throughput", "host", "disabled")
COLUMNS = ["jitter_us", "push_ms", "ready_ms", "read_ms", "metal", "outcome"]
# SHA-256 of decoded, unpadded 16 kHz float32 PCM.
SOURCE = ["6537f232daf4a81a547d616c15237385d627242e7a1dfcfb3fa47dca52a08929",
          "75720c29ddae441eaf28dfefd5d7f9aec79cb4384a152c66e2e7a8766201a1de"]
OUTCOMES = ("enhanced", "fallback", "missing")
COUNTERS = ("cpu_batches", "gpu_batches", "cpu_steps", "gpu_steps")


def need(condition, why):
    if not condition:
        raise ValueError(why)


def number(v):
    need(type(v) in (int, float) and math.isfinite(v) and v >= 0, "invalid measurement")
    return v


def integer(v):
    need(type(v) is int and v >= 0, "invalid count")
    return v


def match(row, key, expected):
    value = row[key]
    ok = integer(value) == expected if type(expected) is int else math.isclose(
        number(value), expected, rel_tol=1e-9, abs_tol=1e-8)
    need(ok, f"{key} differs from recomputed value {expected}")


def p99(values):
    return sorted(values)[(99 * len(values) + 99) // 100 - 1]


def _check(row):
    mode, n, seconds = row["policy"], integer(row["streams"]), integer(row["seconds"])
    need(mode in MODES and 1 <= n <= 512 and 1 <= seconds <= 300 and n * seconds <= 3000,
         "invalid policy or dimensions")
    need(row["device"] == "Apple M5 Pro" and row["os"] and row["input_sha256"] == SOURCE,
         "unexpected device or input clips")
    need(row["mode"] == "asynchronous" and row["clock"] == "mach_wait_until"
         and row["trace_columns"] == COLUMNS, "unknown timing or trace format")
    ticks = 100 * seconds
    for key, expected in dict(cpu_workers=1, batch_limit=32, max_wait_us=800, guard_us=1000,
                              hop_ms=10, deadline_ms=30, warmup_steps=0, frames=ticks*n).items():
        match(row, key, expected)

    wall = number(row["wall_ms"])
    start, end = number(row["start_unix"]), number(row["end_unix"])
    need(start < end and wall >= 10*ticks + 20, "invalid trial window")
    hints = row["host_hints"]
    expected = ["idle", "cpu_busy", "gpu_busy", "memory_busy"] if mode == "host" else ["idle"]
    need([h["hint"] for h in hints] == expected, "incorrect host hint sequence")
    previous = 0
    max_batch = integer(row["max_batch"])
    need(1 <= max_batch <= min(32, n), "invalid maximum batch")
    for index, hint in enumerate(hints):
        phase = number(hint["start_ms"])
        need(max(previous, 1000 * seconds * index / len(hints)) <= phase < wall,
             "invalid hint timing")
        previous = phase
        for route in ("cpu", "gpu"):
            batches = integer(hint[route + "_batches"])
            steps = integer(hint[route + "_steps"])
            need(batches <= steps <= batches * max_batch, "impossible batch size")
    # The wall clock starts at the planned origin. Unix timestamps begin
    # when the pacer first wakes, immediately before the first hint.
    delta = wall - (end-start)*1000
    need(-1 <= delta <= hints[0]["start_ms"] + 1, "Unix and monotonic clocks disagree")
    for key in COUNTERS:
        match(row, key, sum(h[key] for h in hints))
    batches = row["cpu_batches"] + row["gpu_batches"]
    steps = n * (ticks+1)
    need(row["cpu_steps"] + row["gpu_steps"] == steps and steps >= batches-1+max_batch,
         "missing or duplicated inference steps including flush")
    need(integer(row["deadline_dispatches"]) <= batches, "invalid deadline dispatches")
    integer(row["busy_retries"])
    failures = integer(row["gpu_failures"])
    available = row["gpu_available"]
    need(type(available) is bool and isinstance(row["gpu_status"], str), "invalid GPU status")
    if mode == "disabled":
        need(not available and not failures and row["gpu_steps"] == 0, "GPU used despite host veto")
    elif not available:
        need(failures > 0, "missing GPU failure evidence")

    cpu = number(row["user_ms"]) + number(row["system_ms"])
    need(cpu > 0, "missing CPU accounting")
    match(row, "cpu_ms_per_audio_s", cpu / (seconds*n))
    match(row, "average_cpu_cores", cpu / wall)

    need(len(row["lanes"]) == n, "missing lanes")
    seen, total = set(), Counter()
    ready, pushes, reads, rates, tails = [], [], [], [], []
    max_err, longest, gpu_frames = 0., 0, 0
    for j, lane in enumerate(row["lanes"]):
        offset = j*10000//n
        match(lane, "phase_us", offset)
        match(lane, "stream", j+1)
        match(lane, "epoch", 2)
        sha = lane["input_sha256"]
        need(re.fullmatch("[a-f0-9]{64}", sha) and sha not in seen, "invalid or duplicate input")
        seen.add(sha)
        trace = lane["trace"]
        need(len(trace) == ticks, "wrong stream length")
        counts = Counter()
        times = []
        seed = 0x85ebca6b + j
        last_read = last_push = last_ready = 0.
        peak = streak = 0
        for i, (jitter, sent, done, read, gpu, status) in enumerate(trace):
            seed = (1664525*seed + 1013904223) & 0xffffffff
            need(integer(jitter) == (seed >> 8) % 551, "incorrect scheduled jitter")
            now = i*10 + offset/1000
            # The model needs the next input or the scheduled final flush.
            next_seed = (1664525*seed + 1013904223) & 0xffffffff
            next_jitter = (next_seed >> 8) % 551 if i+1 < ticks else 0
            need(number(sent) >= jitter/1000 and number(read) >= 30 and
                 number(done) >= 10 + next_jitter/1000 and
                 last_read <= now+read <= wall+1e-6 and last_push <= now+sent <= wall+1e-6
                 and last_ready <= now+done <= wall+1e-6, f"invalid clocks in lane {j}, tick {i}")
            last_read, last_push, last_ready = now+read, now+sent, now+done
            need(type(gpu) is bool and status in OUTCOMES, "invalid route or delivery")
            need((status == "enhanced") == (done <= 30), "invalid deadline classification")
            gpu_frames += gpu
            counts[status] += 1
            streak = 0 if status == "enhanced" else streak+1
            peak = max(peak, streak)
            times.append(done)
            reads.append(read)
            pushes.append(sent)
        for key in OUTCOMES:
            match(lane, key, counts[key])
        total.update(counts)
        rates.append(100.*counts["enhanced"]/ticks)
        tails.append(p99(times))
        match(lane, "ready_p99_ms", tails[-1])
        match(lane, "longest_unenhanced", peak)
        ready.extend(times)
        longest = max(longest, peak)
        max_err = max(max_err, number(lane["max_abs_error"]))
    # The first hop advances history without producing a playout record.
    need(0 <= row["gpu_steps"] - gpu_frames <= n, "inconsistent GPU frame counts")
    for key in OUTCOMES:
        match(row, key, total[key])
    for key, value in dict(ready_p99_ms=p99(ready), max_stream_p99_ms=max(tails),
                           read_p99_ms=p99(reads), push_offset_p99_ms=p99(pushes),
                           enhanced_pct=100.*total["enhanced"]/(ticks*n),
                           min_stream_enhanced_pct=min(rates), longest_unenhanced=longest,
                           max_abs_error=max_err).items():
        match(row, key, value)
    need(row["accuracy_pass"] is True and max_err <= 5e-5, "PCM outside tolerance")
    return True


def verify(row):
    """Validate one run, preserving measured fallbacks and missing frames."""
    try:
        return _check(row)
    except (KeyError, IndexError, OverflowError, TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid trial data ({exc})") from exc


def verify_all(rows):
    need(isinstance(rows, list) and len(rows) == 63, "expected 63 trials")
    signatures, counts, rounds = {}, Counter(), Counter()
    for i, row in enumerate(rows):
        try:
            verify(row)
        except ValueError as exc:
            raise ValueError(f"trial {i+1} failed ({exc})") from exc
        n = row["streams"]
        need(row["seconds"] == 2 and n in (1, 8, 32) and row["os"] == rows[0]["os"],
             "unexpected series configuration")
        counts[n, row["policy"]] += 1
        if "round" in row:
            rounds[n, row["policy"], integer(row["round"])] += 1
        for j, lane in enumerate(row["lanes"]):
            sha = lane["input_sha256"]
            need(signatures.setdefault(j, sha) == sha, "stream input differs across runs")
    need(all(counts[n,p] == 3 for n in (1, 8, 32) for p in MODES), "incomplete trial matrix")
    if rounds:
        need(len(rounds) == 63 and len({key[2] for key in rounds}) == 3, "round mismatch")
    ordered = sorted(rows, key=lambda r:r["start_unix"])
    need(all(a["end_unix"] <= b["start_unix"] for a,b in zip(ordered,ordered[1:])),
         "repeated or overlapping trial")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        raw = args.archive.read_bytes()
        data = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
        if isinstance(data, list):
            verify_all(data)
            rows = data
        else:
            verify(data)
            rows = [data]
        print(f"Verified {len(rows)} trials, {sum(r['frames'] for r in rows)} frames, "
              f"{sum(r['fallback'] for r in rows)} fallbacks, {sum(r['missing'] for r in rows)} missing.")
    except (OSError, EOFError, ValueError) as exc:
        parser.error(str(exc))
