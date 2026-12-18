"""Run paired 10 ms Hush workloads and summarize measurements without pooling runs.

python3 -B benchmarks/hush_system/residency.py results --ticks 200 --rounds 3
python3 -B benchmarks/hush_system/residency.py quick --cases sync:32 --ticks 24 --rounds 1
python3 -B benchmarks/hush_system/residency.py results --verify

0 = initial path, 1 = GRU state, 2 = state and encoder, 3 = state and
decoder/filter, 4 = full path, 5 = default production scheduler.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(manifest, records):
    levels, rounds = manifest["levels"], manifest["rounds"]
    timings = ("cpu_ms_per_audio_s", "ready_p99_ms", "max_stream_p99_ms", "read_p99_ms",
               "push_p99_ms", "gpu_us", "execution_us", "wall_ms")
    counters = ("frames", "enhanced", "fallback", "missing", "gpu_steps", "cpu_steps",
                "gpu_batches", "cpu_batches", "shader_batches", "tensor_gru_batches",
                "tensor_full_batches", "gpu_failures", "tensor_failures", "gpu_takeovers")
    summary = {}
    for case in manifest["cases"]:
        scenario, count = case.split(":")
        streams = int(count)
        group = summary[case] = {}
        for level in levels:
            rows = [r for r in records if r["streams"] == streams and
                    r["scenario"] == scenario and r["level"] == level]
            require([r["round"] for r in rows] == list(range(1, rounds+1)), "incomplete trials")
            for r in rows:
                n = r["frames"]
                require(r["ticks"] == manifest["ticks"] and n == streams*r["ticks"], "work differs")
                require(n == r["enhanced"] + r["fallback"] + r["missing"], "delivery mismatch")
                require(n + streams == r["gpu_steps"] + r["cpu_steps"], "model step mismatch")
                require(r["gpu_batches"] == sum(r["residency_batches"]) ==
                        r["shader_batches"] + r["tensor_gru_batches"] + r["tensor_full_batches"],
                        "GPU batch mismatch")
                require(level == 5 or r["residency_batches"][level] == r["gpu_batches"] > 0,
                        "unexpected placement")
                require(abs(r["cpu_ms"]/(n*.01)-r["cpu_ms_per_audio_s"]) < 1e-5, "CPU divisor")
                if level:
                    require(r["max_delta_to_control"] is not None and
                            0 <= r["max_delta_to_control"] <= 5e-5, "paired PCM outside tolerance")
                if level == 5 and manifest["device"] == "Apple M5 Pro":
                    require(r["residency_batches"][4] == r["gpu_batches"] > 0,
                            "M5 Pro runtime did not use resident inference")
            result = {k: round(statistics.median(r[k] for r in rows), 6) for k in timings}
            result.update({k: sum(r[k] for r in rows) for k in counters})
            result["residency_batches"] = [sum(r["residency_batches"][j] for r in rows)
                                           for j in range(5)]
            result["max_batch"] = max(r["max_batch"] for r in rows)
            result["worst_ready_p99_ms"] = max(r["ready_p99_ms"] for r in rows)
            result["enhanced_pct"] = round(100 * result["enhanced"] / result["frames"], 6)
            result["max_delta_to_control"] = max((r["max_delta_to_control"] for r in rows
                                                   if r["max_delta_to_control"] is not None), default=None)
            group[str(level)] = result
            ctrl = group["0"]
            result["cpu_change_pct"] = round(100*(result["cpu_ms_per_audio_s"] /
                                                   ctrl["cpu_ms_per_audio_s"] - 1), 3)
            result["ready_p99_change_ms"] = round(result["ready_p99_ms"] - ctrl["ready_p99_ms"], 6)
    require(len(records) == len(summary)*len(levels)*rounds, "unexpected records")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exe", default="build/bin/hush_residency")
    parser.add_argument("--model", default=os.getenv("HUSH_MODEL_BUNDLE", "build-app/models/hush-real-model.tar.gz"))
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cases", default="sync:1,sync:8,sync:32,sync:64,stagger:64,pressure:32")
    parser.add_argument("--levels", default="0,1,2,3,4,5")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    meta, log, result = (args.out / name for name in ("manifest.json", "trials.jsonl", "summary.json"))
    if not args.verify:
        cases, levels = args.cases.split(","), [int(n) for n in args.levels.split(",")]
        require(levels[0] == 0 and len(set(levels)) == len(levels), "start with the control (0)")
        require(len(set(cases)) == len(cases), "duplicate scenario")
        files = [args.exe, args.model, "apps/resources/hush-demo-target.wav",
                 "apps/resources/hush-demo-background.wav"]
        env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
        manifest = dict(cases=cases, levels=levels, ticks=args.ticks, rounds=args.rounds,
                        os=platform.mac_ver()[0],
                        device=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                       text=True).strip(),
                        sha256={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                                for f in files})
        args.out.mkdir(parents=True)
        meta.write_text(json.dumps(manifest, indent=2) + "\n")
        with log.open("x") as out:
            for case in cases:
                scenario, count = case.split(":")
                print(case, file=sys.stderr, flush=True)
                cmd = files + [count, str(args.ticks), scenario, args.levels, str(args.rounds)]
                subprocess.run(cmd, check=True, stdout=out, env=env)
    summary = summarize(json.loads(meta.read_text()), [json.loads(l) for l in log.read_text().splitlines()])
    if args.verify:
        require(json.loads(result.read_text()) == summary, "stored summary differs")
    else:
        result.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for case, group in summary.items():
        print(case, "CPU ms/audio s, ready P99 ms, fallback, missing")
        for level, r in group.items():
            print(f"  {level}  {r['cpu_ms_per_audio_s']:.3f} ({r['cpu_change_pct']:+.1f}%)  "
                  f"{r['ready_p99_ms']:.2f}  {r['fallback']}  {r['missing']}")


if __name__ == "__main__":
    main()
