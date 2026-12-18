"""Validate the pressure matrix, then score the held-out rounds without tuning on them."""
import argparse
import gzip
import json
import math
from statistics import fmean, median


def require(test, reason):
    if not test:
        raise ValueError(reason)


def traffic(window):
    for name, key in (("TOTAL DCS RD", "read_bytes"), ("TOTAL DCS WR", "write_bytes")):
        if key not in window:
            return None
        require(window["units"][name] == "B" and window["raw"][name] == window[key]
                and window[key] >= 0, "invalid DCS traffic or units")
    total = window["read_bytes"] + window["write_bytes"]
    return total / window["duration_s"] / 1e9 if total else None


def validate(src):
    require(src["device"] == "Apple M5 Pro" and src["frames"] == 40 and
            src["hot_repeats"] == 32 and src["hop_ms"] == 10 and src["rounds"] == 6,
            "wrong workload or machine")
    rows = src["runs"]
    expected = {("idle", 0, 0)}
    expected.update((k, n, size) for k, size in (("compute", 0), ("cache", 65536),
                    ("stream", 67108864)) for n in (2, 6))
    require(len(rows) == 84, "missing pressure cases")
    for i in range(6):
        block = rows[14*i:14*(i+1)]
        require(all(r["round"] == i+1 and r["order"] == j+1 for j, r in enumerate(block)),
                "incorrect rounds")
        for kind in ("paced", "hot"):
            cells = {(r["load"], r["threads"], r["working_set_each"])
                     for r in block if r["cadence"] == kind}
            require(cells == expected, "incomplete pressure matrix")
    for r in rows:
        hot = r["cadence"] == "hot"
        n = 32 if hot else 1
        require(r["passes"] == n and len(r["wall_us"]) == n*41 and
                len(r["wake_us"]) == (0 if hot else 41), "incomplete trace")
        require(0 <= r["max_abs"] <= 5e-5 and all(math.isfinite(x) and x > 0 for x in
                [*r["wall_us"], *r["probe_gbs"]]) and len(r["probe_gbs"]) == 6,
                "invalid output, probe or timing")
        require(r["worker_blocks"] >= 2*r["threads"] and (r["threads"] or not r["worker_blocks"]),
                "pressure workers did not run")
        require(r["ahead"]["duration_s"] >= .195 and
                r["during"]["duration_s"] >= (.001 if hot else .399), "sample length")
        r["probe"] = median(r["probe_gbs"])
        r["before_dcs"] = traffic(r["ahead"])
        r["dcs"] = traffic(r["during"])
        r["wall"] = median(r["wall_us"])
        r["worker_gbs"] = (r["worker_logical_bytes"] / (1e6 * r["interval_ms"])
                           if "worker_logical_bytes" in r else None)
        r["wake"] = median(r["wake_us"][1:]) if not hot else 0
        active = sum(x["active_ns"] for x in r["foreground"])
        cycles = sum(x["cycles"] for x in r["foreground"])
        instructions = sum(x["instructions"] for x in r["foreground"])
        r["cpu_us"] = active / 1e3 / (41*n) if active else None
        r["cycles"] = cycles / (41*n) if cycles else None
        r["ghz"] = cycles / active if active and cycles else None
        r["ipc"] = instructions / cycles if instructions and cycles else None
        r["dominant_level"] = (max(r["foreground"], key=lambda x: x["active_ns"])["level"]
                                if active else None)
    mem = src["memory"]
    require([x["streams"] for x in mem["sessions"]] == [1,8,32] and
            all(x["workspace"] > 0 and x["pool_peak_sum"] > 0 for x in mem["sessions"]),
            "missing memory accounting")
    require([x["phase"] for x in mem["snapshots"]] ==
            ["before_model","model_loaded","cpu_1","cpu_8","cpu_32","cpu_released",
             "metal","tensorops","coreml","paths_released"], "missing allocation snapshots")
    require(all(x["phys_footprint"] > 0 and x["resident"] > 0 for x in mem["snapshots"]),
            "invalid VM footprint")
    return rows


def prediction(rows):
    # Each cell's probe is sampled before its own inference window.
    # The baseline and univariate slopes are fixed using rounds 1-4.
    train = [r for r in rows if r["round"] <= 4]
    test = [r for r in rows if r["round"] > 4]
    baseline = median(r["wall"] for r in train)
    result = {"train_cells": len(train), "test_cells": len(test), "constant_us": baseline,
              "constant_mae_us": fmean(abs(baseline - r["wall"]) for r in test)}
    for key in ("probe", "before_dcs"):
        if not all(r[key] is not None for r in rows):
            continue
        x0, y0 = fmean(r[key] for r in train), fmean(r["wall"] for r in train)
        sxx = sum((r[key]-x0)**2 for r in train)
        if not sxx:
            continue
        slope = sum((r[key]-x0)*(r["wall"]-y0) for r in train)/sxx
        errors = [abs(y0+slope*(r[key]-x0) - r["wall"]) for r in test]
        result[key] = dict(slope_us_per_gbs=slope, intercept_us=y0-x0*slope,
                           held_out_mae_us=fmean(errors), worst_abs_us=max(errors))
    return result


def summarize(rows):
    groups, comparisons = [], []
    for count in (0,2,6):
        block = [r for r in rows if r["threads"] == count]
        for load in ("idle","compute","cache","stream"):
            selected = [r for r in block if r["load"] == load]
            if not selected:
                continue
            row = {"load":load, "workers":count}
            for key in ("wall","cpu_us","cycles","ghz","ipc","wake","dcs","probe","worker_gbs"):
                valid = [r[key] for r in selected if r[key] is not None]
                row[key] = median(valid) if len(valid)==6 else None
            groups.append(row)
        if not count:
            continue
        pairs = []
        for i in range(1,7):
            cells = {r["load"]:r for r in block if r["round"] == i}
            x,y = cells["cache"],cells["stream"]
            comparable = (x["ghz"] and y["ghz"] and abs(x["ghz"]/y["ghz"]-1)<=.05 and
                          x["dominant_level"] == y["dominant_level"] and
                          x["thermal_before"] == x["thermal_after"] ==
                          y["thermal_before"] == y["thermal_after"])
            pairs.append(dict(round=i, matched_rate=bool(comparable),
                          wall_delta_us=y["wall"]-x["wall"],
                          cycles_delta=(y["cycles"]-x["cycles"]) if x["cycles"] and y["cycles"] else None))
        matched = [r for r in pairs if r["matched_rate"]]
        comparisons.append(dict(workers=count, matched=len(matched),
                       stream_minus_cache_us=median(r["wall_delta_us"] for r in pairs),
                       matched_us=median(r["wall_delta_us"] for r in matched) if matched else None,
                       matched_cycles=median(r["cycles_delta"] for r in matched) if matched else None,
                       pairs=pairs))
    return dict(median_by_condition=groups, holdout=prediction(rows), stream_vs_cache=comparisons)


def report(src):
    rows = validate(src)
    return dict(device=src["device"], cells=len(rows),
                steps=sum(len(r["wall_us"]) for r in rows),
                maximum_audio_error=max(r["max_abs"] for r in rows),
                thermal_states=sorted({r[s] for r in rows for s in ("thermal_before","thermal_after")}),
                dcs_windows=sum(r["dcs"] is not None for r in rows),
                active_rate_windows=sum(r["ghz"] is not None for r in rows),
                paced=summarize([r for r in rows if r["cadence"]=="paced"]),
                hot=summarize([r for r in rows if r["cadence"]=="hot"]),
                memory=src["memory"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    args = parser.parse_args()
    with (gzip.open if args.file.endswith(".gz") else open)(args.file, "rt") as stream:
        print(json.dumps(report(json.load(stream)), allow_nan=False, indent=2))
