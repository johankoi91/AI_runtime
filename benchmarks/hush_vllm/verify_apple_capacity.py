"""Check benchmark counters, not just the reported rate. Requires Python 3.10+."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(row, external):
    n, frames = row["streams"], row["frames"]
    require(1 <= n <= 1024 and frames == n * 3000, "wrong duration")
    require(row["level"] == 5 and row["scenario"] == "stagger" and row["ticks"] == 3000, "protocol")
    require(1 <= row["max_batch"] <= min(n, row["batch_limit"]) and row["batch_limit"] == 128, "batch size")
    require(row["cpu_steps"] + row["gpu_steps"] == frames + n, "model steps including flush")
    require(row["enhanced"] + row["fallback"] + row["missing"] == frames, "delivery")
    require(sum(row["late_by_third"]) == frames-row["enhanced"] and
            len(row["late_by_third"]) == 3 and all(0 <= t <= frames//3 for t in row["late_by_third"]), "windows")
    require(row["wall_ms"] >= 30000 and row["cpu_ms"] > 0 and
            math.isclose(row["cpu_ms"]/(frames*.01), row["cpu_ms_per_audio_s"], rel_tol=1e-8), "clock")
    require(0 < row["ready_p99_ms"] <= row["ready_p999_ms"] <= row["max_ready_ms"], "percentiles")
    require((row["max_ready_ms"] <= 30) == (frames == row["enhanced"]), "deadline mismatch")
    require(row["gpu_batches"] == sum(row["residency_batches"]) == row["residency_batches"][4] ==
            row["shader_batches"] + row["tensor_gru_batches"] + row["tensor_full_batches"], "GPU accounting")
    require(not any(row[k] for k in ("gpu_failures","tensor_failures","gpu_takeovers")), "device fault")
    if external:
        require(row["cpu_steps"] == frames + n and row["gpu_batches"] == 0, "unexpected Metal path")
        require(row["reference_lanes"] == min(n, 3) and 0 <= row["reference_max_error"] <= 5e-5,
                "reference audio mismatch")
    else:
        require(row["gpu_batches"] > 0, "Metal unused")


def summarize(root):
    probe = json.loads((root / "probe.json").read_text())
    require(probe["device"] == "Apple M5 Pro" and probe["onnxruntime"] == "1.32.0", "device or version")
    case, = (r for r in probe["records"] if
             r["id"] == "hush-batched-CoreMLExecutionProvider-NeuralNetwork-ALL")
    require(case["status"] == "ok" and case["profile"]["executed_nodes"]["CoreMLExecutionProvider"] > 0,
            "no qualified Core ML session")
    out = {"device": probe["device"], "os": probe["os"], "deadline_ms": 30,
           "hop_ms": 10, "duration_s": 30, "coreml_partitions": case["profile"]["executed_nodes"],
           "sha256": {}, "results": {}}
    for name in ("voice", "coreml"):
        file = root / (name + ".jsonl")
        out["sha256"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        group = out["results"][name] = []
        for line in file.read_text().splitlines():
            row = json.loads(line)
            check(row, name == "coreml")
            dest = {key: row[key] for key in ("streams","frames","enhanced","fallback","missing",
                    "late_by_third","cpu_ms_per_audio_s","ready_p99_ms","ready_p999_ms","max_ready_ms",
                    "max_stream_p99_ms","max_batch","wall_ms","longest_gap")}
            dest.update(enhanced_pct=100 * row["enhanced"] / row["frames"])
            group.append(dest)
        require({1,8,32,64,96,128,192,256} <= {r["streams"] for r in group}, "missing comparisons")
        group.sort(key=lambda r:r["streams"])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = summarize(args.root)
    dst = args.root / "summary.json"
    if args.verify:
        require(json.loads(dst.read_text()) == data, "stored summary differs")
    else:
        dst.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    for name, group in data["results"].items():
        for r in group:
            print(f"{name} {r['streams']} {r['cpu_ms_per_audio_s']:.3f} {r['ready_p99_ms']:.3f}"
                  f" {r['ready_p999_ms']:.2f} {r['enhanced_pct']:.5f}% {r['fallback']} {r['missing']}")
