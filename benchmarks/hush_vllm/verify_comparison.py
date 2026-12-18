"""Audit continuous Hush comparison traces independently of engine packages."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from ..hush_system.verify_continuous import (
        SOURCE, COLUMNS, COUNTERS, _audio, _interval, integer, match, need, number)
    from .verify import ROUTE
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hush_system"))
    from verify_continuous import (
        SOURCE, COLUMNS, COUNTERS, _audio, _interval, integer, match, need, number)
    from verify import ROUTE


ENGINES = ("voiceflow", "voiceflow_cpu", "onnxruntime", "vllm")
PHASES = ("single", "ramp8", "ramp32", "peak64", "drop32", "drop8", "single_tail")
LOADS = (1, 8, 32, 64, 32, 8, 1)


def _proof(run, widths):
    name, p = run["engine"], run["proof"]
    external = name in ("onnxruntime", "vllm")
    batches, rows = sum(widths.values()), sum(n * count for n, count in widths.items())
    need(integer(p["pid"]) > 0, "invalid trial PID")
    need(p["warmup_widths"] == ([1, 8, 32, 8, 1] if external else []), "invalid warmup")
    match(p, "batches", batches if external else 0)
    match(p, "rows", rows if external else 0)
    need(p["batch_histogram"] == ({str(k): v for k, v in widths.items()} if external else {}),
         "callback widths differ from the recorded batches")
    need(p["providers"] == (["CPUExecutionProvider"] if name == "onnxruntime" else None),
         "unexpected ONNX Runtime execution provider")
    for key, version in (("onnxruntime", "1.23.2"), ("vllm", "0.11.2"), ("torch", "2.9.0")):
        need(p["versions"][key].split("+")[0] == version, f"unexpected {key} version")
    v = p["vllm"]
    if name == "vllm":
        need(all(v[k] == expected for k, expected in ROUTE.items()) and v["worker_pid"] == p["pid"],
             "wrong vLLM scheduler, executor or process")
        match(v, "cached_rows", 0)
        match(v, "encode_calls", batches)
        match(v, "scheduled_rows", rows)
        need(batches <= integer(v["forwards"]) <= rows, "invalid vLLM model invocation count")
    else:
        need(v is None, "unexpected vLLM evidence")


def _lane(lane, j, ticks, stop, batches):
    start = 0 if j == 0 else 1 if j < 8 else 2 if j < 32 else 3
    end = len(LOADS) - start
    offset = int(f"{j:06b}"[::-1], 2) * 10000 // 64
    for key, value in dict(stream=j+1, epoch=1, phase_us=offset, start_stage=start, end_stage=end).items():
        match(lane, key, value)
    trace = lane["trace"]
    need(len(trace) == ticks*(end-start), "wrong stream length")
    last_id = 0

    def observe(metal, batch, width, decision, wait, execution, remaining, reason):
        nonlocal last_id
        need(type(metal) is bool and integer(batch) > last_id and 1 <= integer(width) <= 32,
             "out-of-order, duplicate or invalid batch")
        last_id = batch
        number(wait)
        need(number(execution) > 0 and number(decision) >= 0, "invalid dispatch timing")
        need(type(remaining) in (int, float) and math.isfinite(remaining), "invalid deadline slack")
        need(isinstance(reason, str) and reason, "missing dispatch reason")
        descriptor = (metal, width, decision, execution, reason)
        item = batches.setdefault(batch, [descriptor, 0])
        need(item[0] == descriptor, "mixed routes or widths within a batch")
        item[1] += 1

    # The first hop consumes compute, and the flush returns the final audio frame.
    first = lane["first_step"]
    observe(first["metal"], *(first[k] for k in COLUMNS[8:]))
    seed = 0x85ebca6b + j
    previous = (0., 0., 0.)
    for i, frame in enumerate(trace):
        jitter, push, ready, read_ms, metal, status, valid, error, *dispatch = frame
        seed = (1664525*seed + 1013904223) & 0xffffffff
        need(integer(jitter) == (seed >> 8) % 551 and integer(valid) == 160, "changed jitter or hop")
        release = (start*ticks+i)*10 + offset/1000.
        clocks = tuple(release+number(x) for x in (push, ready, read_ms))
        nxt = (((1664525*seed+1013904223) & 0xffffffff) >> 8) % 551 if i+1 < len(trace) else 0
        need(push >= jitter/1000 and read_ms >= 30 and ready >= 10+nxt/1000 and
             all(a <= b+1e-6 and b <= stop+1e-5 for a, b in zip(previous, clocks)),
             f"invalid stream {j+1} clock at hop {i}")
        previous = clocks
        need(status == ("enhanced" if ready <= 30 else "fallback"), "wrong playout decision")
        need(number(error) <= 5e-5, "PCM error outside tolerance")
        observe(metal, *dispatch)
    _audio(lane, [trace])


def verify(run):
    name, ms = run["engine"], integer(run["stage_ms"])
    need(name in ENGINES and run["mode"] == "continuous" and 500 <= ms <= 5000 and ms % 10 == 0,
         "invalid scenario")
    need(run["cpu_only"] is (name != "voiceflow") and run["device"] == "Apple M5 Pro" and
         run["os"] and run["input_sha256"] == SOURCE and run["trace_columns"] == COLUMNS,
         "unexpected hardware, input or schema")
    ticks = ms // 10
    stages, lanes = run["stages"], run["lanes"]
    need(len(lanes) == 64 and len(stages) == len(PHASES), "incomplete trial")
    for key, value in dict(cpu_workers=1, batch_limit=32, hop_ms=10, deadline_ms=30,
                           max_wait_us=800, guard_us=1000, frames=ticks*sum(LOADS)).items():
        match(run, key, value)
    need(run["accuracy_pass"] is True, "failed PCM comparison")
    integer(run["busy_retries"])
    hashes = {l["input_sha256"] for l in lanes}
    need(len(hashes) == 64 and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
         "changed or repeated stream inputs")
    batches = {}
    for j, lane in enumerate(lanes):
        _lane(lane, j, ticks, number(run["end_ms"]), batches)
    need(sorted(batches) == list(range(1, len(batches)+1)), "gap in batch IDs")
    _interval(run, [l["trace"] for l in lanes])
    widths = Counter()
    cursor = 1
    for i, stage in enumerate(stages):
        need(stage["name"] == PHASES[i] and stage["streams"] == LOADS[i], "wrong stage")
        need(i*ms <= stage["start_ms"] < (i+1)*ms, "late stage start")
        if i:
            for unit in ("ms", "unix"):
                need(stage["start_"+unit] == stages[i-1]["end_"+unit], "stage timing gap")
        groups = []
        for lane in lanes:
            if lane["start_stage"] <= i < lane["end_stage"]:
                a = (i-lane["start_stage"])*ticks
                groups.append(lane["trace"][a:a+ticks])
        need(len(groups) == LOADS[i], "wrong stage population")
        _interval(stage, groups)
        # Completion counters use actual timestamps, not the input release window.
        counts = Counter()
        limit = cursor + integer(stage["cpu_batches"]) + integer(stage["gpu_batches"])
        need(limit <= len(batches)+1, "too many batches")
        while cursor < limit:
            (metal, width, *_), count = batches[cursor]
            need(count == width, "missing stream in batch")
            widths[width] += 1
            prefix = "gpu" if metal else "cpu"
            counts[prefix+"_steps"] += width
            counts[prefix+"_batches"] += 1
            cursor += 1
        for key in ("cpu_steps", "gpu_steps", "cpu_batches", "gpu_batches"):
            match(stage, key, counts[key])
    need(cursor == len(batches)+1, "unaccounted batches")
    for key in ("start_ms", "start_unix", "end_ms", "end_unix"):
        need(run[key] == stages[0 if key.startswith("start") else -1][key], "wrong trial bounds")
    for key in ("user_ms", "system_ms", *COUNTERS):
        match(run, key, sum((integer if key in COUNTERS else number)(p[key]) for p in stages))
    for row in [run, *stages]:
        need(row["fault_injected"] is False and not any(row[k] for k in
             ("gpu_failures", "gpu_recoveries", "gpu_takeovers", "rejected_steps")),
             "unexpected fault or rejected work")
    need(run["cpu_steps"]+run["gpu_steps"] == run["frames"]+64 and
         run["deadline_dispatches"] <= len(batches), "invalid work totals")
    need(run["gpu_available"] is (name == "voiceflow") and
         bool(run["gpu_steps"]) == (name == "voiceflow"), "unexpected GPU usage")
    match(run, "max_batch", max(widths))
    _proof(run, widths)
    return True


def verify_all(rows):
    need(len(rows) == 12 and Counter(r["engine"] for r in rows) == Counter({k: 3 for k in ENGINES}),
         "expected three rounds of all four configurations")
    signatures = set()
    for r in rows:
        verify(r)
        signatures.add((r["os"], r["stage_ms"], tuple(l["input_sha256"] for l in r["lanes"]),
                        tuple(sorted(r["proof"]["versions"].items()))))
    need(len(signatures) == 1, "inconsistent input, duration, OS or package versions")
    need(len({r["proof"]["pid"] for r in rows}) == len(rows), "expected separate processes")
    ordered = sorted(rows, key=lambda r: r["start_unix"])
    need(all(a["end_unix"] <= b["start_unix"] for a, b in zip(ordered, ordered[1:])),
         "overlapping trials")
    return True


def _load(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)


def read(path):
    row = _load(path)
    verify(row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    path = parser.parse_args().source
    try:
        if path.is_dir():
            rows = []
            for index in (1, 2, 3):
                for engine in ENGINES:
                    row = _load(path / f"{index}-{engine}.json.gz")
                    need(row["engine"] == engine, "filename and engine disagree")
                    rows.append(row)
            verify_all(rows)
        else:
            rows = [read(path)]
        print(f"Verified {len(rows)} trials, {sum(r['frames'] for r in rows)} frames, "
              f"{sum(r['fallback'] for r in rows)} fallbacks, {sum(r['missing'] for r in rows)} missing.")
    except (OSError, EOFError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
