"""Check four VoiceFlow dynamic captures. Accept raw JSON or gzip in any combination.

Counts, per-stream extrema and the tail can be reconstructed. The producer
retains percentiles, not all timings: pooled quantiles are checked for bounds,
never estimated by averaging window or stream percentiles.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

OUTCOMES = ("frames", "enhanced", "fallback", "missing")
COUNTERS = OUTCOMES + (
    "planned", "submitted", "observed_frames", "ready_observations", "state_only",
    "window_repairs", "resets", "discarded", "dropped_input", "reset_missing",
    "recoveries", "queue_full", "queue_busy", "injected_gaps", "consume_over_1ms",
    "consume_over_10ms", "background_due", "background_submitted", "background_completed",
    "longest_fallback", "longest_unenhanced", "memory_peak_footprint_bytes",
)
SCENARIOS = ("regular", "recovery-full", "recovery-fast", "inject-gap")
DEMAND = ((30, 4), (60, 16), (90, 32), (130, 48), (160, 32), (180, 16), (200, 4))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def count(value):
    return type(value) is int and value >= 0


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def close(a, b):
    return finite(a) and finite(b) and math.isclose(a, b, abs_tol=1e-7)


def read(path):
    with path.open("rb") as f:
        compressed = f.read(2) == b"\x1f\x8b"
    with (gzip.open if compressed else open)(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def streams(row, final, budget):
    entries = row["streams"]
    require(isinstance(entries, list), "stream list missing")
    by_id = {}
    for s in entries:
        i = s["id"]
        require(count(i) and i > 0 and i not in by_id, "invalid or duplicate stream")
        by_id[i] = s
        require(all(count(s[k]) for k in OUTCOMES + ("observed", "resets", "dropped_input",
                                                     "longest_fallback", "longest_unenhanced")), "stream counts")
        require(s["frames"] == s["enhanced"] + s["fallback"] + s["missing"], "stream conservation")
        require(s["frames"] or s["observed"], "empty stream record")
        require(close(s["enhanced_pct"], 100*s["enhanced"]/s["frames"] if s["frames"] else 100),
                "stream enhanced percentage")
        require(s["longest_fallback"] <= min(s["fallback"], s["longest_unenhanced"])
                and s["longest_unenhanced"] <= s["fallback"] + s["missing"], "stream streak")
        require(bool(s["longest_fallback"]) == bool(s["fallback"]) and
                bool(s["longest_unenhanced"]) == bool(s["fallback"] + s["missing"]), "missing streak")
        require(finite(s["p99_ms"]) and (s["p99_ms"] > 0) == bool(s["observed"]), "stream readiness")
        require(finite(s["consume_p99_ms"]) and
                (s["consume_p99_ms"] >= budget if s["frames"] else s["consume_p99_ms"] == 0),
                "invalid read-return p99")
    for metric, n, high, identity in (
            ("p99_ms", "observed", "max_stream_p99_ms", "worst_ready_stream"),
            ("consume_p99_ms", "frames", "max_stream_consume_p99_ms", "worst_consume_stream"),
            ("enhanced_pct", "frames", "min_stream_enhanced_pct", "lowest_enhanced_stream")):
        candidates = [s for s in entries if s[n]]
        worst = (min if metric == "enhanced_pct" else max)(candidates, key=lambda s: s[metric], default={})
        require(row[identity] == worst.get("id", 0) and
                close(row[high], worst.get(metric, 100 if metric == "enhanced_pct" else 0)), identity)
        if metric != "enhanced_pct":
            pooled = row[("all_" if final else "") + metric]
            values = [s[metric] for s in candidates] or [0]
            require(finite(pooled) and min(values)-1e-7 <= pooled <= max(values)+1e-7,
                    "pooled " + metric + " outside constituent quantiles")
    return by_id


def recovery(data, scenario, lanes):
    if scenario not in ("recovery-fast", "recovery-full"):
        require("recovery" not in data, "unexpected recovery trial")
        return None
    r = data["recovery"]
    require(r["mode"] == scenario.split("-")[1] and r["speech_guard"] is False,
            "wrong recovery path")
    # RecoveryTrial numbers foreground channels from one; the shared runtime
    # also allocates IDs to background handles before these channels open.
    require(r["stream"] == 1 and lanes, "invalid recovery channel")
    runtime_id = next(iter(lanes))
    require(r["resets"] == lanes[runtime_id]["resets"], "reset mismatch")
    for k in ("state_only", "window_repairs"):
        require(r[k] == data[k], "inconsistent " + k)
    require(count(r["pause_after_input_steps"]) and finite(r["requested_pause_ms"]) and
            r["requested_pause_ms"] > 0, "invalid pause")
    require(type(r["pause_observed"]) is bool and type(r["recovered"]) is bool and
            type(r["reference_checked"]) is bool, "recovery flags")
    if r["pause_observed"]:
        require(finite(r["pause_ms"]) and r["pause_ms"] >= r["requested_pause_ms"]-1e-6, "short pause")
    else:
        require(r["pause_ms"] is None and not r["recovered"], "unobserved pause")
    if r["recovered"]:
        require(finite(r["recovery_ms"]) and count(r["first_stable_frame"]) and
                r["first_stable_frame"] + 10 <= data["duration_s"]*100, "invalid recovery interval")
    else:
        require(r["recovery_ms"] is None and r["first_stable_frame"] == -1, "unrecovered timing")
    require(finite(r["tolerance"]) and r["tolerance"] > 0, "invalid tolerance")
    errors = r["first_max_abs"], r["next_11_max_abs"]
    if r["reference_checked"]:
        require(r["recovered"] and r["resets"] == 0 and all(map(finite, errors)) and
                r["first_stable_frame"] <= r["reference_first_frame"] <= data["duration_s"]*100-12,
                "invalid seam reference")
        passed = max(errors) <= r["tolerance"]
    else:
        require(errors == (None, None), "untested seam has recorded errors")
        passed = False
    require(r["accuracy_passed"] is passed, "incorrect accuracy flag")
    return dict(r, runtime_stream_id=runtime_id)


def verify(data, scenario):
    rows = data["timeline"]
    require(len(rows) == 200 and data["duration_s"] == 20 and data["budget_ms"] == 30,
            "unexpected experiment timing")
    require(data["device"] and data["backend"] and scenario in SCENARIOS, "invalid run")
    # The final stream list is emitted in foreground slot order. Only the
    # active prefix receives input, independent of global stream numbering.
    ids = [s["id"] for s in data["streams"]]
    require(0 < len(ids) <= 32 and all(count(v) and v for v in ids)
            and len(ids) == len(set(ids)) and ids == sorted(ids), "foreground roster")
    require(len(ids) == data["peak_admitted"] == max(p["admitted"] for p in rows),
            "peak foreground allocation")
    prev, last_routes = Counter(), [0]*4
    totals, demands = defaultdict(Counter), Counter()
    peak, due, active = 0, 0, 0
    last_pause = 0
    budget = data["budget_ms"]
    for i, row in enumerate(rows + [data]):
        final = i == len(rows)
        try:
            require(row["ok"] is True and row["type"] == ("done" if final else "progress")
                    and row["device"] == data["device"] and
                    row["clock_model"] == "independent_producer_consumer", "clock or run state")
            require(close(row["second"], min(i+1, len(rows))/10), "sampling grid")
            require(all(count(row[k]) and row[k] >= prev[k] for k in COUNTERS), "rolling counters")
            require(count(row["admitted"]) and count(row["requested"]) and
                    row["admitted"] <= min(32, row["requested"], active+4) and
                    row["deferred"] == row["requested"] - row["admitted"] and
                    1 <= row["workers"] <= row["max_workers"] == 4, "admission decision")
            if not final:
                request = next(n for end, n in DEMAND if i < end)
                require(row["requested"] == request and row["pressure"] is (100 <= i < 130),
                        "demand or pressure schedule")
                due += 5 if row["pressure"] else 1
                for j in ids[:row["admitted"]]:
                    demands[j] += 10
            else:
                require(all(row[k] == prev[k] for k in ("workers","pressure","requested","admitted",
                                                        "p99_ms","consume_p99_ms")), "last window mismatch")
            active = row["admitted"]
            pending_ids = set(ids[:active])
            require(row["planned"] == sum(demands.values()) == row["submitted"] + row["dropped_input"],
                    "input count")
            require(row["observed_frames"] == row["ready_observations"] + row["state_only"] + row["window_repairs"]
                    and row["observed_frames"] + row["discarded"] <= row["submitted"], "trace count")
            if scenario != "recovery-fast":
                require(row["state_only"] == row["window_repairs"] == 0, "unexpected pruning")
            require(row["frames"] == row["enhanced"] + row["fallback"] + row["missing"] and
                    row["consume_over_10ms"] <= row["consume_over_1ms"] <= row["frames"],
                    "delivery counters")
            require(row["resets"] == row["queue_full"]+row["queue_busy"]+row["injected_gaps"]
                    and row["recoveries"] <= row["resets"] and row["reset_missing"] <= row["missing"]
                    and row["injected_gaps"] <= int(scenario == "inject-gap"), "gap conservation")
            require(row["background_completed"] <= row["background_submitted"] <= row["background_due"] == due,
                    "background counts")
            pause = row["background_longest_no_progress_ms"]
            require(finite(pause) and pause+1e-6 >= last_pause, "background gap")
            last_pause = pause
            require(count(row["memory_footprint_bytes"]) and row["memory_footprint_bytes"] > 0 and
                    count(row["memory_rss_bytes"]) and row["memory_rss_bytes"] > 0, "memory sample")
            peak = max(peak, row["memory_footprint_bytes"])
            require(row["memory_peak_footprint_bytes"] >= peak, "peak memory")
            routes = row["projection_routes"]
            require(len(routes) == 4 and all(count(n) and n >= m for n,m in zip(routes,last_routes))
                    and row["projection_degraded"] <= routes[0] and row["projection_switches"] <= sum(routes),
                    "projection counters")
            last_routes = routes
            lanes = streams(row, final, budget)
            for k in OUTCOMES + ("observed",):
                field = "ready_observations" if k == "observed" else k
                require(sum(s[k] for s in lanes.values()) == row[field] - (0 if final else prev[field]),
                        "stream totals for " + k)
            if final:
                require(set(lanes) == set(demands), "wrong final stream IDs")
                for j,s in lanes.items():
                    require(s["frames"] == demands[j] and all(s[k] >= totals[j][k]
                            for k in OUTCOMES + ("observed", "longest_unenhanced", "longest_fallback")),
                            "lost tail or stream observations")
                    require(sum(s[k]-totals[j][k] for k in OUTCOMES[1:]) == (3 if j in pending_ids else 0),
                            "invalid per-stream drain")
                for k in ("resets", "dropped_input"):
                    require(sum(s[k] for s in lanes.values()) == row[k], "per-stream " + k)
            else:
                for j,s in lanes.items():
                    require(j in demands, "unknown stream")
                    for k in OUTCOMES + ("observed",):
                        totals[j][k] += s[k]
                    for k in ("longest_fallback", "longest_unenhanced"):
                        totals[j][k] = max(totals[j][k],s[k])
                for j,planned in demands.items():
                    require(totals[j]["frames"] == planned-(3 if j in pending_ids else 0),
                            "wrong outstanding frame count")
            for k in ("longest_fallback", "longest_unenhanced"):
                local = max((s[k] for s in lanes.values()), default=0)
                require(row[k] == local if final else row[k] >= local, "continuous " + k)
            prev = row
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{'final' if final else 'window '+str(i+1)}: {exc}") from exc
    memory = data["memory"]
    require(memory["sampled_peak_footprint"] == data["memory_peak_footprint_bytes"]
            == max(peak, memory["after_warmup_footprint"]) and
            memory["growth_after_warmup"] == memory["end_footprint"]-memory["after_warmup_footprint"]
            and memory["end_footprint"] == data["memory_footprint_bytes"], "memory summary")
    require(data["observed_frames"]+data["discarded"] == data["submitted"]
            and data["planned"] == data["frames"] and data["reset_missing"] >= data["dropped_input"],
            "unresolved tail")
    require(data["background_completed"] == due and count(data["background_by_last_deadline"])
            and data["background_by_last_deadline"] <= due, "incomplete background drain")
    if scenario == "inject-gap":
        require(data["injected_gaps"] == 1 and count(data["injected_tick"])
                and data["injected_tick"]+3 < data["recovered_tick"] <= data["duration_s"]*100+2
                and data["recoveries"] >= 1 and data["dropped_input"] >= 1, "unverified gap")
    else:
        require(data["injected_tick"] == data["recovered_tick"] == -1, "unexpected injection timestamp")
    r = recovery(data,scenario,lanes)
    fields = ("frames","enhanced","fallback","missing","all_p99_ms","all_consume_p99_ms",
              "max_stream_p99_ms","worst_ready_stream","max_stream_consume_p99_ms","worst_consume_stream",
              "min_stream_enhanced_pct","lowest_enhanced_stream","longest_fallback","longest_unenhanced",
              "consume_over_1ms","consume_over_10ms","state_only","window_repairs","discarded",
              "resets","recoveries","injected_gaps","dropped_input","reset_missing","peak_admitted",
              "background_by_last_deadline","background_due","background_longest_no_progress_ms",
              "memory_peak_footprint_bytes","cpu_ms_per_audio_s")
    result = {key:data[key] for key in fields}
    result.update(windows=len(rows),streams=len(lanes),foreground_ids=ids,
                  enhanced_pct=100*data["enhanced"]/data["frames"],
                  footprint_growth_bytes=memory["growth_after_warmup"])
    if r is not None:
        result["recovery"] = r
    if scenario == "inject-gap":
        result["gap_to_recovery_ms"] = (data["recovered_tick"]-data["injected_tick"])*10
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=4, metavar="CAPTURE",
                        help="regular, recovery-full, recovery-fast, inject-gap (.json or .json.gz)")
    args = parser.parse_args()
    results, signature = {}, None
    try:
        for scenario,path in zip(SCENARIOS,args.files):
            data = read(path)
            key = (data["device"],data["backend"],data["fixed_workers"])
            if signature is None:
                signature = key
            require(key == signature, "incompatible device, backend or worker policy")
            results[scenario] = verify(data, scenario)
        full, fast = (results[k]["recovery"] for k in SCENARIOS[1:3])
        require(all(full[k] == fast[k] for k in ("stream","requested_pause_ms","pause_after_input_steps",
                                                "speech_guard","tolerance")), "mismatched recovery experiment")
        print(json.dumps(dict(device=signature[0],backend=signature[1],fixed_workers=signature[2],
                              records_consistent=True,runs=results), indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, OSError, EOFError, ArithmeticError) as exc:
        parser.error(f"{scenario} ({path}): {exc}")


if __name__ == "__main__":
    main()
