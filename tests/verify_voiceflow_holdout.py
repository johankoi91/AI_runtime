"""Rebuild the per-frame holdout comparisons without loading any inference engine."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median


POLICIES = ("baseline", "cpu", "metal", "tensorops", "coreml", "queue", "pressure",
            "no_transfer", "no_hysteresis", "auto")
FIXED = POLICIES[1:5]


def require(condition, name):
    if not condition:
        raise ValueError(name)


def num(x):
    require(type(x) in (int, float) and math.isfinite(x), "expected a finite measurement")
    return x


def same(x, y, field):
    if y is None:
        require(x is None, field)
    else:
        require(math.isclose(num(x), num(y), rel_tol=1e-8, abs_tol=2e-6), field)


def mean(xs):
    return fmean(xs) if xs else None


def phase_key(run):
    return [(s["first"], s["end"], s["load"], s["gain_db"]) for s in run["phases"]]


def inspect(run, n, threshold):
    mode = run["policy"]
    require(run["frames"] == n and run["completed_by_deadline"] +
            run["missed_or_unfinished"] == n, "delivery accounting")
    for key in ("pressure_cpu_ms", "foreground_cpu_ms", "wall_ms"):
        require(num(run[key]) >= 0, key)
    for key in ("pressure_energy_mj", "foreground_energy_mj"):
        require(run[key] is None or num(run[key]) > 0, key)
    if not run["complete"]:
        require(run["reason"] and not run["accuracy_pass"], "incomplete run marked as valid")
        return
    require(run["reason"] == "" and len(run["trace"]) == n, "incomplete trace")
    pos, last = 0, 0
    phases = run["phases"]
    for s in phases:
        load = s["load"]
        require(load in (0, 1, 2) and s["first"] == pos < s["end"] <= n and
                -24 <= s["gain_db"] <= -3, "invalid pressure schedule")
        require(last <= num(s["start_ms"]) <= num(s["end_ms"]), "nonmonotonic pressure times")
        sec = (s["end_ms"]-s["start_ms"])/1000
        require(s["read_write_bytes"] == (s["iterations"] * 32768 * 8 if load == 2 else 0),
                "read/write accounting")
        require(s["fma"] == (s["iterations"] * 8192 if load == 1 else 0), "compute accounting")
        same(s["read_write_gb_s"], s["read_write_bytes"]/sec/1e9 if sec else 0., "throughput")
        pos, last = s["end"], s["end_ms"]
    require(pos == n and {p["load"] for p in phases} == {0, 1, 2}, "pressure phase coverage")
    times, errors, max_abs, votes = [], [], 0., [0, 0, 0, 0]
    for i, row in enumerate(run["trace"]):
        require(row["frame"] == i and 0 <= row["segment"] < len(phases), "frame index")
        s = phases[row["segment"]]
        require(s["first"] <= i < s["end"], "load mismatch")
        start, ready = num(row["start_ms"]), num(row["ready_ms"])
        require(9.99 <= start <= ready, "incorrect analysis clock")
        same(row["compute_us"], (ready-start)*1000., "frame time")
        require(row["pressure_covered"] is
                (s["start_ms"] <= i*10+start and i*10+ready <= s["end_ms"]), "pressure overlap")
        times.append(ready)
        require(num(row["max_abs"]) >= 0, "PCM error")
        max_abs = max(max_abs, row["max_abs"])
        if mode == "baseline":
            votes[0] += 1
            continue
        p = row["executed"]
        require(p in range(4) and row["requested"] in range(4), "projection identity")
        require(row["profile_load"] == (0 if mode == "queue" else s["load"]), "cost class")
        require(len(row["forecast_us"]) == 4 and num(row["forecast_us"][p]) >= 0, "forecast")
        if mode in FIXED:
            require(row["requested"] == FIXED.index(mode), "fixed policy request")
        if row["degraded"]:
            require(p == 0, "invalid fallback")
        else:
            require(p == row["requested"], "unexpected dispatch")
            errors.append(abs(row["forecast_us"][p]-num(row["elapsed_us"])))
        if mode == "no_hysteresis":
            require(not row["held"], "unexpected hysteresis")
        votes[p] += 1
    same(run["max_abs"], max_abs, "maximum PCM error")
    require(run["accuracy_pass"] is (max_abs <= threshold), "accuracy verdict")
    require(run["completed_by_deadline"] == sum(x <= 30 for x in times), "deadline count")
    same(run["ready_p99_ms"], sorted(times)[(n*99+99)//100-1], "P99")
    same(run["cpu_ms_per_audio_s"], run["foreground_cpu_ms"]/(n*.01), "CPU normalization")
    require(run["routes"] == votes, "executed path counts")
    require(run["prediction_samples"] == (len(errors) if run["accuracy_pass"] else 0), "MAE sample count")
    same(run["prediction_mae_us"], mean(errors) if run["accuracy_pass"] else None, "MAE")
    if mode != "baseline":
        trace = run["trace"]
        for field, step in (("decision_us", "decision_us"), ("projection_us", "elapsed_us"),
                            ("handoff_us", "handoff_us"), ("predicted_transition_us", "transition_us")):
            same(run[field], fmean(num(f[step]) for f in trace), field)
        for field in ("held", "degraded", "copy_bytes"):
            require(run[field] == sum(f[field] for f in trace), field)


def valid(run):
    return run["complete"] and run["accuracy_pass"]


def paired(run, table):
    if not run["complete"]:
        return
    regrets, diffs, changes = [], [], 0
    ungated = table["no_hysteresis"]
    for i, row in enumerate(run["trace"]):
        regret = delta = None
        if run["policy"] != "baseline" and valid(run) and row["pressure_covered"] and not row["degraded"]:
            estimates = {}
            for p, name in enumerate(FIXED):
                if not valid(table[name]):
                    continue
                ref = table[name]["trace"][i]
                if ref["pressure_covered"] and ref["executed"] == p and not ref["degraded"]:
                    estimates[p] = ref["elapsed_us"]
            eligible = [us for p, us in estimates.items() if row["forecast_us"][p] >= 0]
            if row["executed"] in estimates and len(eligible) >= 2:
                chosen = estimates[row["executed"]]
                regret = chosen-min(eligible)
                regrets.append(regret)
                if valid(ungated):
                    base = ungated["trace"][i]
                    if base["pressure_covered"] and not base["degraded"] and base["executed"] in estimates:
                        delta = chosen-estimates[base["executed"]]
                        diffs.append(delta)
                        changes += row["executed"] != base["executed"]
        same(row.get("paired_regret_us"), regret, "per-frame paired regret")
        same(row.get("paired_delta_vs_no_hysteresis_us"), delta, "per-frame gate effect")
    require(run["paired_samples"] == len(regrets) and run["paired_slower"] == sum(x > 0 for x in regrets),
            "paired count")
    require(run["pairs_vs_no_hysteresis"] == len(diffs) and run["changed_vs_no_hysteresis"] == changes,
            "gate disagreement count")
    same(run["paired_regret_us"], mean(regrets), "mean paired regret")
    same(run["paired_delta_vs_no_hysteresis_us"], mean(diffs), "mean paired gate effect")


def verify(data):
    require(data["mode"] == "projection_holdout" and data["hop"] == 160 and data["rate"] == 16000
            and data["budget_ms"] == 30 and data["tolerance"] == 5e-5, "unexpected experiment")
    require(1 <= data["rounds"] == len(data["holdouts"]) <= 8 and 90 <= data["frames"] <= 3000,
            "invalid dimensions")
    require(len(data["profiles"]) == 4 and data["profiles"][0]["eligible"], "missing CPU reference")
    for profile in data["profiles"]:
        require(not profile["eligible"] or (0 <= profile["worst_error"] <= 5e-5 and
                len(profile["median_us"]) == 3 and min(profile["median_us"]) > 0), "unqualified projection")
    results, seen = [], set()
    for idx, block in enumerate(data["holdouts"]):
        require(block["round"] == idx+1 and block["seed"] == (data["seed"]+0x9e3779b9*idx) % 2**32
                and block["main"] == ("A" if idx % 2 else "B"), "holdout identity")
        require(block["input_sha256"] not in seen and len(block["input_sha256"]) == 64, "reused input")
        seen.add(block["input_sha256"])
        require(tuple(r["policy"] for r in block["runs"]) == (POLICIES[::-1] if idx%2 else POLICIES),
                "strategy order")
        table = {r["policy"]: r for r in block["runs"]}
        pattern = None
        for r in block["runs"]:
            inspect(r, data["frames"], data["tolerance"])
            if r["complete"]:
                if pattern is None:
                    pattern = phase_key(r)
                require(phase_key(r) == pattern, "unmatched pressure or mix")
        for r in block["runs"]:
            paired(r, table)
            item = {k: v for k, v in r.items() if k not in ("trace", "phases")}
            if r["complete"]:
                phases = r["phases"]
                item["pressure_bytes"] = sum(s["read_write_bytes"] for s in phases)
                item["pressure_fma"] = sum(s["fma"] for s in phases)
                item["pressure_max_gap_ms"] = max(s["max_no_progress_ms"] for s in phases)
                item["phase_boundary_frames"] = sum(not f["pressure_covered"] for f in r["trace"])
                item["pressure_median_gb_s"] = median(s["read_write_gb_s"] for s in phases if s["load"] == 2)
                if valid(r) and valid(table["baseline"]):
                    item["cpu_delta_vs_baseline_ms"] = r["foreground_cpu_ms"]-table["baseline"]["foreground_cpu_ms"]
                    item["cpu_delta_vs_baseline_us_per_frame"] = item["cpu_delta_vs_baseline_ms"]*1000/r["frames"]
            results.append(dict(round=idx+1, **item))
    fields = ("ready_p99_ms", "cpu_ms_per_audio_s", "foreground_cpu_ms", "pressure_cpu_ms",
              "foreground_energy_mj", "pressure_energy_mj", "pressure_median_gb_s", "pressure_max_gap_ms",
              "prediction_mae_us", "paired_regret_us", "paired_delta_vs_no_hysteresis_us",
              "decision_us", "handoff_us", "predicted_transition_us", "projection_us",
              "cpu_delta_vs_baseline_us_per_frame")
    aggregate = {}
    for mode in POLICIES:
        rows = [r for r in results if r["policy"] == mode]
        aggregate[mode] = {k: median(r[k] for r in rows)
                           if all(valid(r) and r.get(k) is not None for r in rows) else None
                           for k in fields}
        for field in ("completed_by_deadline","missed_or_unfinished","changed_vs_no_hysteresis","pairs_vs_no_hysteresis"):
            aggregate[mode][field] = sum(r.get(field,0) for r in rows)
        aggregate[mode]["valid_rounds"] = sum(valid(r) for r in rows)
    return {**{k:v for k,v in data.items() if k != "holdouts"}, "runs": results, "aggregate": aggregate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    path = parser.parse_args().recording
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    summary = verify(json.loads(raw))
    summary["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
