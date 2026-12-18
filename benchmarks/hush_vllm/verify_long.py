"""Audit fixed-concurrency Hush measurements from the per-hop ledger.

Run with one .json[.gz] file to validate a trial, or the directory to write
summary.json. Use --verify on that directory to check an existing summary.
Requires only the Python standard library and the adjacent verification code.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from .verify_comparison import (SOURCE, COLUMNS, COUNTERS, _audio, _interval,
                                    _load, _proof, integer, match, need, number)
else:
    from verify_comparison import (SOURCE, COLUMNS, COUNTERS, _audio, _interval,
                                   _load, _proof, integer, match, need, number)


ENGINES = ("voiceflow", "onnxruntime", "vllm")
LOADS = (1, 8, 32, 64)


def _lane(lane, j, ticks, stop, batches):
    phase = int(f"{j:06b}"[::-1], 2) * 10000 // 64
    for k, v in dict(stream=j+1, epoch=1, phase_us=phase, start_stage=0, end_stage=1).items():
        match(lane, k, v)
    trace = lane["trace"]
    need(len(trace) == ticks, f"stream {j+1} length changed")
    last_id = 0

    def observe(metal, batch, width, decision, wait, execution, remaining, reason):
        nonlocal last_id
        need(type(metal) is bool and integer(batch) > last_id and 1 <= integer(width) <= 32,
             "invalid batch, repeated stream or out-of-order inference")
        last_id = batch
        number(wait)
        number(decision)
        need(number(execution) > 0 and type(remaining) in (int, float)
             and math.isfinite(remaining), "invalid service time or remaining budget")
        need(isinstance(reason, str) and reason, "missing dispatch reason")
        descriptor = (metal, width, decision, execution, reason)
        entry = batches.setdefault(batch, [descriptor, 0])
        need(entry[0] == descriptor, f"conflicting routes within batch {batch}")
        entry[1] += 1

    # The first hop primes the model. The final trace row belongs to its flush.
    first = lane["first_step"]
    observe(first["metal"], *(first[k] for k in COLUMNS[8:]))
    seed = 0x85ebca6b + j
    previous = (0., 0., 0.)
    for i, frame in enumerate(trace):
        jitter, push, ready, read, metal, status, valid, error, *dispatch = frame
        seed = (1664525*seed + 1013904223) & 0xffffffff
        need(integer(jitter) == (seed >> 8) % 551 and integer(valid) == 160,
             "unexpected injection jitter or hop size")
        nxt = (((1664525*seed+1013904223) & 0xffffffff) >> 8) % 551 if i+1 < ticks else 0
        release = i*10 + phase/1000.
        clocks = tuple(release + number(value) for value in (push, ready, read))
        need(push >= jitter/1000 and read >= 30 and ready >= 10+nxt/1000
             and all(a <= b + 1e-6 and b <= stop + 1e-5 for a, b in zip(previous, clocks)),
             f"invalid stream {j+1} clock at hop {i}")
        previous = clocks
        need(status == ("enhanced" if ready <= 30 else "fallback"), "wrong delivery decision")
        need(number(error) <= 5e-5, "PCM outside tolerance")
        observe(metal, *dispatch)
    _audio(lane, [trace])


def _timing(groups, begin, end):
    # Nearest-rank percentiles over all releases in the window. A late result
    # stays in the window of its original input, regardless of completion time.
    times = sorted(frame[2] for trace in groups for frame in trace[begin:end])
    n = len(times)
    hits = sum(t <= 30 for t in times)
    return dict(start_s=begin/100, end_s=end/100, frames=n, enhanced=hits,
                enhanced_pct=hits*100./n, ready_p99_ms=times[(99*n+99)//100-1],
                ready_p999_ms=times[(999*n+999)//1000-1], ready_max_ms=times[-1])


def validate(run):
    engine, proof = run["engine"], run["proof"]
    need(engine in ENGINES and run["mode"] == "fixed", "wrong engine or benchmark")
    if engine == "onnxruntime":
        need(proof["binding"] == "C++", "expected native ONNX Runtime")
        need(type(proof.get("batched", False)) is bool, "invalid batching flag")
    elif proof.get("batched"):
        raise ValueError("unexpected ONNX batching flag")
    voice = engine == "voiceflow"
    need(run["cpu_only"] is (not voice) and run["device"] == "Apple M5 Pro" and run["os"]
         and run["input_sha256"] == SOURCE and run["trace_columns"] == COLUMNS,
         "unexpected hardware, source audio or trace format")
    ms = integer(run["stage_ms"])
    lanes = run["lanes"]
    ticks, n = ms//10, len(lanes)
    need(500 <= ms <= 40000 and ms % 10 == 0 and n in LOADS, "invalid duration or stream count")
    for key, value in dict(cpu_workers=1, batch_limit=32, hop_ms=10, deadline_ms=30,
                           max_wait_us=800, guard_us=1000, frames=ticks*n,
                           capacity=max(512, ticks+2)).items():
        match(run, key, value)
    need(run["accuracy_pass"] is True, "failed PCM comparison")
    integer(run["busy_retries"])
    hashes = {lane["input_sha256"] for lane in lanes}
    need(len(hashes) == n and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
         "duplicate or invalid audio input")
    batches = {}
    for j, lane in enumerate(lanes):
        _lane(lane, j, ticks, number(run["end_ms"]), batches)
    need(sorted(batches) == list(range(1, len(batches)+1)), "batch ID gap")
    widths, counts = Counter(), Counter()
    for (metal, width, *_), rows in batches.values():
        need(width == rows, "incomplete batch")
        widths[width] += 1
        prefix = "gpu" if metal else "cpu"
        counts[prefix+"_steps"] += rows
        counts[prefix+"_batches"] += 1
    for key in ("cpu_steps", "gpu_steps", "cpu_batches", "gpu_batches"):
        match(run, key, counts[key])
    match(run, "max_batch", max(widths))
    need(run["cpu_steps"] + run["gpu_steps"] == n*(ticks+1), "model steps incomplete")
    need(integer(run["deadline_dispatches"]) <= len(batches), "impossible dispatch count")
    need(run["gpu_available"] is voice and bool(run["gpu_steps"]) == voice,
         "unexpected GPU execution")
    match(run, "resident_batches", run["gpu_batches"])
    match(run, "tensor_full_batches", 0)  # a batch cannot exceed 32
    match(run, "gpu_batches", integer(run["shader_batches"])+integer(run["tensor_gru_batches"]))
    need(run["tensor_gru_batches"] <= widths[31]+widths[32], "ineligible TensorOps width")
    _proof(run, widths)
    groups = [lane["trace"] for lane in lanes]
    stage, = run["stages"]
    need(stage["name"] == "fixed" and stage["streams"] == n, "wrong stage")
    for row in (run, stage):
        _interval(row, groups)
        need(row["fault_injected"] is False and not any(row[k] for k in
             ("gpu_failures", "gpu_recoveries", "gpu_takeovers", "rejected_steps")),
             "unexpected failure or rejected work")
    for key in ("start_ms", "start_unix", "end_ms", "end_unix"):
        need(stage[key] == run[key], "inconsistent trial boundaries")
    for key in ("user_ms", "system_ms", *COUNTERS):
        match(stage, key, run[key])
    result = {k: run[k] for k in (
        "wall_ms", "cpu_ms_per_audio_s", "average_cpu_cores", "throughput_fps", "goodput_fps",
        "frames", "enhanced", "enhanced_pct", "fallback", "missing", "longest_unenhanced",
        "ready_p99_ms", "read_p99_ms", "max_stream_p99_ms", "min_stream_enhanced_pct",
        "max_abs_error", "cpu_steps", "gpu_steps", "cpu_batches", "gpu_batches", "max_batch",
        "start_unix", "end_unix", "capacity", "resident_batches", "shader_batches",
        "tensor_gru_batches", "tensor_full_batches")}
    timing = _timing(groups, 0, ticks)
    result.update(ready_p999_ms=timing["ready_p999_ms"], ready_max_ms=timing["ready_max_ms"],
                  streams=n, preopen=run.get("preopen",False),
                  first_second_fallback=sum(frame[5]=="fallback" for trace in groups for frame in trace[:100]),
                  post_start=_timing(groups,100,ticks) if ticks>100 else None,
                  cpu_ms=run["user_ms"]+run["system_ms"], duration_ms=ms,
                  batch_histogram={str(k): widths[k] for k in sorted(widths)},
                  vllm=proof["vllm"], pid=proof["pid"],
                  windows=[_timing(groups, start, min(start+1000, ticks))
                           for start in range(0, ticks, 1000)])
    if engine == "onnxruntime":
        result["session_runs"] = proof["batches"] if proof.get("batched") else proof["rows"]
    return result


def summarize(root, loads=LOADS, preopen=False):
    engines = list(ENGINES)
    if any(root.glob("onnx_batch-*.json.gz")):
        engines.append("onnx_batch")
    trials = {name: {} for name in engines}
    signatures, order = {}, []
    for engine in engines:
        for streams in loads:
            path = root / f"{engine}-{streams}.json.gz"
            run = _load(path)
            row = validate(run)
            need(row["preopen"] is preopen, "stream admission mismatch")
            name = "onnx_batch" if run["proof"].get("batched") else run["engine"]
            need(engine == name and row["streams"] == streams, f"filename disagrees with {path}")
            need(row["duration_ms"] == 30000, "expected 30 continuous seconds for every stream")
            signature = tuple(lane["input_sha256"] for lane in run["lanes"])
            need(signatures.setdefault(streams, signature) == signature, "unpaired stream inputs")
            if not order:
                os_version, versions = run["os"], run["proof"]["versions"]
            need((run["os"], run["proof"]["versions"]) == (os_version, versions),
                 "OS or library versions changed across trials")
            row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            trials[engine][str(streams)] = row
            order.append(row)
            del run
    order.sort(key=lambda row: row["start_unix"])
    need(all(a["end_unix"] <= b["start_unix"] for a, b in zip(order, order[1:])),
         "overlapping measurement windows")
    need(len({r["pid"] for r in order}) == len(order), "expected independent processes")
    return dict(device="Apple M5 Pro", os=os_version, versions=versions, input_sha256=SOURCE,
                hop_ms=10, deadline_ms=30, stage_ms=30000, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--verify", action="store_true", help="compare with summary.json")
    parser.add_argument("--preopen",action="store_true")
    args = parser.parse_args()
    try:
        if args.source.is_dir():
            data = summarize(args.source,(32,64),True) if args.preopen else summarize(args.source)
            dest = args.source / "summary.json"
            if args.verify:
                need(json.loads(dest.read_text()) == data, "stored summary disagrees with traces")
            else:
                dest.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
            for engine, group in data["trials"].items():
                for width, row in group.items():
                    print(f"{engine} {width}  CPU {row['cpu_ms_per_audio_s']:.3f} ms/audio s"
                          f"  P99 {row['ready_p99_ms']:.2f} ms  P99.9 {row['ready_p999_ms']:.2f} ms"
                          f"  on time {row['enhanced_pct']:.4f}%  fallback {row['fallback']}"
                          f"  missing {row['missing']}")
        else:
            print(json.dumps(validate(_load(args.source)), allow_nan=False))
    except (OSError, EOFError, KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
