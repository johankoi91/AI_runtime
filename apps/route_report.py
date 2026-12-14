"""Check the per-job records from route_hush and build a standalone HTML replay."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

LABELS = {
    "cpu": "单 CPU 队列",
    "metal": "固定 Metal 混合",
    "shape": "仅按任务规模",
    "rr": "两条路径轮流执行",
    "weighted": "按校准速度固定分流",
    "queue": "按队列预测（不更新）",
    "adaptive": "1 CPU + Metal 动态",
    "two_cpu": "2 CPU 队列",
    "two_hybrid": "2 CPU + Metal 动态",
    "four_cpu": "4 CPU 队列",
    "four_hybrid": "4 CPU + Metal 动态",
}
HYBRID = {"adaptive", "two_hybrid", "four_hybrid"}


def load(path):
    rows = []
    with path.open() as f:
        for record in csv.DictReader(f, delimiter=" "):
            typed = {}
            for key, value in record.items():
                if key in ("path", "policy"):
                    typed[key] = value
                elif key.endswith("_us") or key == "max_abs_error":
                    typed[key] = float(value)
                    if not math.isfinite(typed[key]) or typed[key] < 0:
                        raise ValueError("invalid measurement")
                else:
                    typed[key] = int(value)
            rows.append(typed)
    return rows


def report(rows):
    summary = []
    expected = None
    if {r["policy"] for r in rows} != set(LABELS):
        raise ValueError("missing or unknown strategy")
    for policy, label in LABELS.items():
        subset = [r for r in rows if r["policy"] == policy]
        waves = defaultdict(list)
        last = {}
        for r in subset:
            route = r["path"]
            if route not in ("cpu", "metal") or r["max_abs_error"] > 5e-5:
                raise ValueError("path or output mismatch")
            if policy in HYBRID or policy == "queue":
                gap = (r["second_q_us"] + r["second_us"]) - (r["cpu_q_us"] + r["cpu_us"])
                if abs(gap) > 1e-3 and (gap < 0) != (route == "metal"):
                    raise ValueError("route does not minimize predicted finish time")
            key = (r["trial"], r["stream"])
            if r["switch"] != int(last.get(key, route) != route):
                raise ValueError("stream path mismatch")
            last[key] = route
            waves[r["trial"], r["wave"]].append(r)
        if len(waves) != 84 or len(subset) != 492:
            raise ValueError("incomplete four-round experiment")
        for wave in waves.values():
            if any(r["width"] != len(wave) for r in wave) or len({r["stream"] for r in wave}) != len(wave):
                raise ValueError("incomplete wave or overlapping stream")
        schedule = [(r["trial"], r["wave"], r["stream"], r["steps"]) for r in subset]
        if expected is not None and schedule != expected:
            raise ValueError("arrival sequence changed between policies")
        expected = schedule
        times = sorted(r["completion_us"] / 1000 for r in subset)
        summary.append(dict(label=label, mean_ms=statistics.mean(times),
                            p99_ms=times[math.ceil(.99 * len(times)) - 1],
                            wave_ms=statistics.mean(max(r["completion_us"] for r in wave) / 1000
                                                    for wave in waves.values()),
                            metal=sum(r["path"] == "metal" for r in subset), total=len(times)))
    return {"rows": [r for r in rows if r["policy"] in HYBRID], "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = report(load(args.input))
    template = Path(__file__).with_name("route_replay.html").read_text()
    if template.count("__ROUTE_DATA__") != 1:
        raise ValueError("invalid template")
    safe = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    args.output.write_text(template.replace("__ROUTE_DATA__", safe.replace("<", r"\u003c")))


if __name__ == "__main__":
    main()
