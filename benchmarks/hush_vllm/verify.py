"""Audit a paced trials.json.gz independently of the inference packages."""
import argparse
import gzip
import json
import math
import re
from statistics import fmean


# apps/resources/assets.sha256 and benchmarks/hush_vllm/model.json
ASSETS = {
    "hush-real-model.tar.gz": "45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6",
    "hush-demo-target.wav": "df4fd63168e32cc77ec0f1f784e9803cfb303cf2867344f91cb69d9605fb35fc",
    "hush-demo-background.wav": "38ab1cd38ad2ef245dc54d359ebdd25dfd35090136b1ba31da52a8489fbdd298",
    "hush-step.onnx": "f728fb3ac6c71247c9f13e5351aa6adef0ca33eec27cd7daa26e64a9e65ceed0",
}
ROUTE = dict(engine="vllm.v1.engine.llm_engine.LLMEngine",
             scheduler="vllm.v1.core.sched.scheduler.Scheduler",
             executor="vllm.v1.executor.uniproc_executor.UniProcExecutor")
PRIMARY = ["voiceflow", "onnxruntime", "vllm"]
SAMPLES, HOP = 165905, 160
FRAMES = math.ceil(SAMPLES / HOP)
TICKS = FRAMES + 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), "non-finite or non-numeric metric")
    return x


def p99(values):
    return sorted(values)[math.ceil(.99 * len(values)) - 1]


def inspect(row, n, engine):
    require("failure" not in row and row["smoke"] is False and row["accuracy_passed"] is True
            and row["samples_per_stream"] == SAMPLES and row["ticks"] == TICKS,
            "failed, shortened or incomplete trial")
    errors = row["max_abs"]
    require(set(errors) == {"mask", "coefs", "history", "gru", "raw", "wet"},
            "missing numerical comparisons")
    for key, value in errors.items():
        require(0 <= number(value) <= (5e-5 if key in ("raw", "wet") else 2e-4),
                f"{key} exceeds tolerance")
    proof = row["vllm"]
    if engine == "vllm":
        require(all(proof[k] == v for k, v in ROUTE.items()) and proof["worker_pid"] == row["pid"]
                and proof["encode_calls"] == TICKS and proof["scheduled_rows"] == TICKS * n
                and type(proof["forwards"]) is int and TICKS <= proof["forwards"] <= TICKS * n
                and proof["cached_rows"] == 0, "inconsistent vLLM route, worker or counters")
    else:
        require(proof is None, "unexpected vLLM counters")

    trace = row["trace"]
    graph, ready, play, flags, counts = (trace[k] for k in
        ("graph_batch_us", "ready_ms", "playout_ms", "enhanced", "samples_per_lane"))
    require(len(graph) == TICKS and all(number(x) > 0 for x in graph) and
            all(len(a) == FRAMES for a in (ready, play, flags, counts)), "invalid trace length or latency")
    # The graph at tick i+1 emits frame i. Both clocks are relative to frame i.
    previous_ready, previous_play = graph[0] / 1000, 0
    for i, (r, p, flag, count) in enumerate(zip(ready, play, flags, counts)):
        require(number(r) + 1e-6 >= max(10, previous_ready) + graph[i + 1] / 1000 and
                number(p) + 1e-6 >= max(30, previous_play), f"impossible clock at frame {i}")
        require(type(flag) is int and flag == int(r <= 30), f"incorrect fallback at frame {i}")
        require(type(count) is int and count == min(HOP, SAMPLES - i * HOP),
                f"missing or extra samples at frame {i}")
        previous_ready, previous_play = r - 10, p - 10

    user, system = number(row["user_ms"]), number(row["system_ms"])
    require(min(user, system) >= 0 and user + system > 0, "invalid process CPU time")
    cpu = (user + system) / (SAMPLES / 16000)
    expected = dict(graph_batch_mean_us=fmean(graph), graph_batch_p99_us=p99(graph),
                    ready_p99_ms=p99(ready), playout_p99_ms=p99(play),
                    cpu_ms_per_scene_second=cpu, cpu_ms_per_audio_second=cpu / n,
                    on_time_percent=100 * sum(flags) / FRAMES)
    for key, value in expected.items():
        require(math.isclose(number(row[key]), value, rel_tol=1e-10), f"wrong {key}")
    require(row["fallback_frames"] == (FRAMES - sum(flags)) * n and
            row["missing_samples"] == (SAMPLES - sum(counts)) * n, "incorrect delivery counters")


def verify(data, sizes):
    env, trials = data["environment"], data["trials"]
    require(data["mode"] == "paced" and data["streams"] == sizes, "unexpected mode or streams")
    require(env["chip"] == "Apple M5 Pro" and env["macos"] and env["device"] == "cpu" and
            env["precision"] == "float32" and (env["hop_ms"], env["deadline_ms"], env["warmup"])
            == (10, 30, 32), "unexpected hardware or workload")
    require(env["packages"]["vllm"].split("+")[0] == "0.11.2", "unexpected vLLM version")
    hashes = env["sha256"]
    require(all(hashes[k] == v for k, v in ASSETS.items()), "changed model or audio")
    required = {"graph.bin", "graph.json", "libvoiceflow_bench.dylib", "bridge.mm", "trial.py",
                "benchmark.py", "vllm_engine.py", "hush_torch.py", "export_onnx.py", "run.sh", "setup.sh"}
    require(required <= hashes.keys() and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()),
            "incomplete source or artifact hashes")
    order = [(n, i + 1, e) for n in sizes for i in range(3)
             for e in PRIMARY[i:] + PRIMARY[:i] + ["torch"]]
    require([(r["streams"], r["round"], r["engine"]) for r in trials] == order,
            "missing, repeated or reordered comparison")
    inputs, pids = {}, set()
    for row, (n, round_id, engine) in zip(trials, order):
        pid, digest = row["pid"], row["features_sha256"]
        require(type(pid) is int and pid > 0 and pid not in pids, "expected fresh trial processes")
        pids.add(pid)
        require(re.fullmatch("[0-9a-f]{64}", digest) and inputs.setdefault(n, digest) == digest,
                f"mismatched features for {n} streams")
        try:
            inspect(row, n, engine)
        except ValueError as exc:
            raise ValueError(f"{engine} x{n} round {round_id}: {exc}") from exc
    require(len(set(inputs.values())) == len(sizes), "reused features across stream counts")
    print(f"Verified {len(trials)} trials, {sum(r['streams'] for r in trials) * FRAMES} audio frames, "
          f"{sum(r['fallback_frames'] for r in trials)} fallbacks, 0 missing samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--streams", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1, 2, 4, 8])
    args = parser.parse_args()
    try:
        with gzip.open(args.archive, "rt", encoding="utf-8") as file:
            verify(json.load(file), sorted(set(args.streams)))
    except (OSError, EOFError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise SystemExit(f"Verification failed: {error}") from error
