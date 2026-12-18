"""Audit a VoiceFlow real-time report, optionally replaying its complete JSONL trace."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

DISTRIBUTIONS = ("ready_ms", "consume_ms", "consume_late_ms", "producer_lag_ms",
                 "enqueue_to_start_ms", "scheduler_wait_ms", "execution_ms")
TOTALS = ("frames", "accepted", "enhanced", "fallback", "missing", "ready_by_deadline",
          "discarded", "read_after_deadline", "consume_over_1ms", "consume_over_10ms")
PEAKS = ("longest_fallback", "longest_unenhanced", "queue_depth_peak", "pool_peak_bytes")
STALL_MS = {"steady": 0, "stall40": 40, "stall80": 80, "gap": 200}
GAPS = {"queue_full", "input_busy", "producer_late"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), "expected finite number")
    return x


def same(a, b, name):
    require(math.isclose(number(a), number(b), rel_tol=1e-10, abs_tol=.000002), name+" mismatch")


def nonnegative(x):
    return type(x) is int and x >= 0


class Histogram:
    """Match the bounded 10 us upper buckets. JSON timestamps have nanosecond resolution."""
    def __init__(self):
        self.n = self.total = self.peak = 0
        self.bins = Counter()

    def add(self, value):
        v = round(number(value), 6)
        require(v >= 0, "negative elapsed time")
        self.bins[min(16384, math.ceil(round(v*100, 4)))] += 1
        self.n += 1
        self.total += v
        self.peak = max(self.peak, v)

    def check(self, saved, name):
        if not self.n:
            require(saved is None, name+" should be unavailable")
            return
        require(saved and self.n == saved["n"], name+" count")
        same(saved["mean"], self.total/self.n, name+" mean")
        same(saved["max"], self.peak, name+" max")
        require(saved["overflow"] == self.bins[16384], name+" overflow")
        for pct in (50, 95, 99):
            rank = (self.n*pct + 99)//100
            for index, n in sorted(self.bins.items()):
                rank -= n
                if rank <= 0:
                    expected = self.peak if index == 16384 else min(index*.01, self.peak)
                    # Decimal subtraction may shift a value exactly on an
                    # integer bucket boundary by one floating-point ulp.
                    actual = number(saved["p"+str(pct)])
                    require(expected-.000002 <= actual <= expected+.010002, name+" percentile")
                    break


class Replay:
    def __init__(self, stats):
        self.stats = stats
        self.counts = Counter()
        self.hist = {k: Histogram() for k in DISTRIBUTIONS}
        self.epoch = 2
        self.first_gap = self.recovery = None
        self.streak = self.fallback = self.stable = 0
        self.last_read = 0

    def accept(self, row, config):
        c = self.counts
        i, why, sent = row["i"], row["reason"], row["status"]
        require((i, row["epoch"], row["sample"], row["valid"]) ==
                (c["frames"], self.epoch, i*160, 160), "sample or epoch discontinuity")
        release, deadline = i*10, i*10+30
        require((row["release_ms"], row["deadline_ms"]) == (release, deadline), "changed clock")
        begin, end = number(row["read_begin_ms"]), number(row["consume_ms"])
        require(max(self.last_read, deadline)-.000002 <= begin <= end <= config["wall_ms"]+.001,
                "consumer clock order")
        if config.get("precise_clock"):
            require(begin >= deadline, "consumer read before deadline")
        self.last_read = end
        accepted, discarded = row["accepted"], row["discarded"]
        require(type(accepted) is bool and type(discarded) is bool and
                sent in ("enhanced", "fallback", "missing"), "invalid outcome")
        require(discarded == (why in GAPS or why == "reset_discard"), "unexplained discard")
        if why in GAPS:
            require(sent == "missing" and (not accepted or
                    (why == "queue_full" and i == config["planned_ticks"]-1)), "invalid gap")
            self.epoch += 1
            c["resets"] += 1
            c["queue_full"] += why == "queue_full"
            if self.first_gap is None:
                self.first_gap = i
        elif why == "reset_discard":
            # A reset can invalidate an outstanding trace even after the
            # corresponding fallback has already been consumed.
            require(accepted and sent in ("fallback", "missing"), "invalid reset discard")
        else:
            require(accepted and sent != "missing", "unexplained missing audio")

        offered = row["offered_ms"]
        require((offered is None) == (why == "producer_late"), "unexpected offer time")
        if offered is not None:
            if config.get("precise_clock"):
                require(number(offered) >= release, "producer submitted before release")
            self.hist["producer_lag_ms"].add(number(offered)-release)
        ready = row["ready_ms"]
        if ready is None:
            require(discarded and sent != "enhanced" and row["path"] is None and
                    row["enqueued_ms"] is None and row["start_ms"] is None, "missing execution")
        else:
            enqueued, started = number(row["enqueued_ms"]), number(row["start_ms"])
            require(accepted and offered is not None and offered <= enqueued <= started <= number(ready)
                    <= config["wall_ms"]+.001, "execution clock order")
            require(row["path"] == "cpu-planned" and 0 <= row["worker"] < config["cpu_workers"]
                    and 1 <= row["queue"] <= config["capacity"] and number(row["service_us"]) > 0
                    and number(row["backlog_us"]) >= 0, "invalid execution metadata")
            self.hist["ready_ms"].add(ready-release)
            self.hist["enqueue_to_start_ms"].add(started-enqueued)
            self.hist["scheduler_wait_ms"].add(number(row["wait_us"])/1000)
            self.hist["execution_ms"].add(number(row["exec_us"])/1000)
            c["ready_by_deadline"] += ready <= deadline
            if sent == "enhanced":
                require(not discarded and why == "on_time" and ready <= deadline, "late or stale replay")
            elif not discarded:
                require(why == ("late_result" if ready > deadline else "unavailable_at_read"),
                        "wrong fallback reason")

        late = round(end-deadline, 6)
        self.hist["consume_ms"].add(end-release)
        self.hist["consume_late_ms"].add(late)
        c["read_after_deadline"] += late > 0
        c["consume_over_1ms"] += late > 1
        c["consume_over_10ms"] += late > 10
        c["frames"] += 1
        c["accepted"] += accepted
        c["discarded"] += discarded
        c[sent] += 1
        self.fallback = self.fallback+1 if sent == "fallback" else 0
        self.streak = self.streak+1 if sent != "enhanced" else 0
        c["longest_fallback"] = max(c["longest_fallback"], self.fallback)
        c["longest_unenhanced"] = max(c["longest_unenhanced"], self.streak)
        c["queue_depth_peak"] = max(c["queue_depth_peak"], row["queue"])
        c["pool_peak_bytes"] = max(c["pool_peak_bytes"], row["pool_bytes"])
        if self.recovery is None and deadline >= self.stats.get("stall_end_ms", math.inf):
            self.stable = self.stable+1 if sent == "enhanced" else 0
            if self.stable == 10:
                self.recovery = i-9

    def check(self):
        row = self.stats
        for k in TOTALS+PEAKS+("resets", "queue_full"):
            require(row[k] == self.counts[k], f"stream {row['id']} {k} mismatch")
        require(row["first_gap_frame"] == self.first_gap and row["epoch"] == self.epoch,
                "reset accounting mismatch")
        require(row.get("first_stable_frame") == self.recovery, "incorrect recovery interval")
        for k, distribution in self.hist.items():
            distribution.check(row[k], k)


def verify_stats(s, n):
    require(all(nonnegative(s[k]) for k in TOTALS+PEAKS), "negative frame count")
    require(s["frames"] == n == s["enhanced"]+s["fallback"]+s["missing"] and
            s["enhanced"] <= s["ready_by_deadline"] <= s["accepted"] <= n and
            s["longest_fallback"] <= s["fallback"] and
            s["longest_fallback"] <= s["longest_unenhanced"] <= n-s["enhanced"] and
            s["consume_over_10ms"] <= s["consume_over_1ms"] <= s["read_after_deadline"] <= n,
            "delivery accounting mismatch")
    same(s["enhanced_pct"], 100*s["enhanced"]/n, "enhanced rate")
    observed = s["ready_ms"]["n"] if s["ready_ms"] else 0
    require(s["ready_by_deadline"] <= observed <= s["accepted"] and n-observed <= s["discarded"],
            "lost inference or unaccounted discard")
    for k in DISTRIBUTIONS:
        d = s[k]
        if k in ("consume_ms", "consume_late_ms"):
            require(d and d["n"] == n, "incomplete consumer observations")
        elif k != "producer_lag_ms":
            require((d["n"] if d else 0) == observed, "incomplete model observations")
        if d is None:
            continue
        require(0 < d["n"] <= n and 0 <= d["overflow"] <= d["n"] and
                0 <= number(d["mean"]) <= number(d["max"])+.000002 and
                0 <= number(d["p50"]) <= number(d["p95"]) <= number(d["p99"]) <= d["max"]+.000002,
                "inconsistent "+k+" distribution")
    same(s["consume_ms"]["mean"], s["consume_late_ms"]["mean"]+30, "consumer delay")


def check_controls(d, planned_background):
    # Original saved measurements predate clock and policy instrumentation.
    if not any(k in d for k in ("precise_clock","adaptive_workers","pacing","timer","worker_control")):
        return
    n, size, maximum = d["planned_ticks"], d["sessions"], d["cpu_workers"]
    precise, adaptive = d["precise_clock"], d["adaptive_workers"]
    require(type(precise) is bool and type(adaptive) is bool and 1 <= maximum <= 128 and
            d["timer"] == ("mach_wait_until" if precise else "sleep_until"), "clock mode mismatch")
    for label,expected in (("producer",n),("consumer",n),("background",planned_background)):
        clock = d["pacing"][label]
        require(number(clock["thread_cpu_ms"]) >= 0 and nonnegative(clock["interruptions"]) and
                nonnegative(clock["fallbacks"]) and clock["fallbacks"] <= int(precise) and
                (precise or not clock["interruptions"]), "invalid clock measurement")
        lag = clock["wake_lag_ms"]
        if not expected:
            require(lag is None, "unused background clock")
            continue
        require(lag and lag["n"] == expected and 0 <= number(lag["mean"]) <= number(lag["max"])+.000002 and
                0 <= number(lag["p50"]) <= number(lag["p95"]) <= number(lag["p99"]) <= lag["max"]+.000002
                and 0 <= lag["overflow"] <= expected, "invalid clock wake samples")

    ctrl = d["worker_control"]
    require(ctrl["policy"] == ("voice_admission_fixed_demand" if adaptive else "fixed") and
            ctrl["requested_frames"] == d["summary"]["frames"] == n*size,
            "control policy discarded requested work")
    ticks = ctrl["ticks_by_active"]
    require(len(ticks) == maximum and all(nonnegative(v) and v%10 == 0 for v in ticks) and sum(ticks)==n,
            "worker tick accounting mismatch")
    same(ctrl["mean_active"],sum(i*v for i,v in enumerate(ticks,1))/n,"mean active workers")
    windows = n//10 if adaptive else 0
    decisions = ctrl["decisions"]
    require(ctrl["decision_count"] == windows and len(decisions) == min(windows,8192) and
            ctrl["decisions_omitted"] == windows-len(decisions) and nonnegative(ctrl["changes"]),
            "worker decision cadence mismatch")
    if not adaptive:
        require(ticks[-1] == n and ctrl["changes"] == 0, "fixed worker count changed")
        return
    # Replay VoiceAdmission on recorded observations. The worker recommendation
    # is advisory; below requested capacity all lanes stay open, with no shed.
    admitted, active, quiet, cooldown, previous, changes = 0,1,0,0,0,0
    histogram = [0]*maximum
    for i,x in enumerate(decisions):
        forecast, p99 = number(x["forecast_us"]), number(x["p99_ms"])
        require(x["tick"] == i*10 and forecast > 0 and p99 >= 0 and type(x["missed"]) is bool and
                nonnegative(x["queue"]) and x["queue"] <= d["capacity"] and
                nonnegative(x["observations"]) and (x["observations"] or p99 == 0),
                "invalid scheduling observation")
        fit = int(min(8,max(1,7000/forecast)))
        busy = x["missed"] or p99>25 or x["queue"]>=3
        cooldown = 3 if busy else max(0,cooldown-1)
        target = 0 if forecast>7000 else min(size,fit*maximum)
        if not cooldown and admitted<target:
            admitted = min(target,admitted+4)
        need = maximum if cooldown else min(maximum,max(1,(admitted+fit-1)//fit))
        if need>=active:
            active,quiet=need,0
        else:
            quiet += 1
            if quiet>=5:
                active,quiet=active-1,0
        selected = maximum if admitted<size else active
        require((x["admitted_estimate"],x["recommended"],x["active"]) == (admitted,active,selected),
                "worker choice disagrees with observed load")
        histogram[selected-1] += 10
        if previous and selected!=previous:
            changes += 1
        previous = selected
    require(all(a<=b for a,b in zip(histogram,ticks)) and changes <= ctrl["changes"] <=
            changes+ctrl["decisions_omitted"], "worker history disagrees with totals")


def verify(report, trace=None):
    d = report
    require((d["mode"], d["backend"], d["clock_model"], d["rate"], d["hop"], d["budget_ms"],
             d["capacity"], d["quantile_bucket_ms"]) ==
            ("realtime", "cpu-planned", "independent_producer_consumer", 16000, 160, 30, 12, .01),
            "unexpected real-time configuration")
    n, size, rows, s = d["planned_ticks"], d["sessions"], d["streams"], d["summary"]
    require(n == d["seconds"]*100 and n > 0 and 1 <= size <= 384 and
            [x["id"] for x in rows] == list(range(1,size+1)) and d["scenario"] in STALL_MS,
            "invalid input schedule")
    require(d["audio_s"] == d["seconds"]*size and number(d["wall_ms"]) >= (n-1)*10+30 and
            min(number(d["user_ms"]), number(d["system_ms"])) >= 0, "invalid measurement window")
    same(d["cpu_ms_per_audio_s"], (d["user_ms"]+d["system_ms"])/d["audio_s"], "process CPU")
    if "energy_status" in d:
        status = d["energy_status"]
        require(d["energy_scope"] == "process_only" and status in ("disabled","unavailable","ok"),
                "invalid energy scope")
        if status == "ok":
            require(number(d["process_energy_nj"]) > 0, "invalid energy delta")
            same(d["process_energy_mj_per_audio_s"], d["process_energy_nj"]/1e6/d["audio_s"], "energy")
        else:
            require(d["process_energy_nj"] is None and d["process_energy_mj_per_audio_s"] is None,
                    "unavailable energy must be null")
    verify_stats(s, n*size)
    for row in rows:
        verify_stats(row, n)
        require(row["epoch"] == 2+row["resets"] and 0 <= row["queue_full"] <= row["resets"] and
                0 <= row["max_queued_sampled"] <= row["queue_peak"] <= 12 and
                not row["trace_dropped"] and not row["output_full"], "queue or generation mismatch")
        require((row["first_gap_frame"] is None) == (row["resets"] == 0), "invalid first gap")
    for k in TOTALS+("resets","queue_full"):
        require(sum(x[k] for x in rows) == s[k], "aggregate "+k)
    for k in PEAKS+("max_queued_sampled",):
        require(max(x[k] for x in rows) == s[k], "aggregate "+k)
    for metric, field, index in (("ready_ms","max_stream_p99_ms","worst_ready_stream"),
                                 ("consume_ms","max_stream_consume_p99_ms","worst_consume_stream")):
        values = [x[metric]["p99"] if x[metric] else 0 for x in rows]
        require(1 <= s[index] <= size and values[s[index]-1] == max(values) == s[field], "wrong worst stream")
    rates = [x["enhanced_pct"] for x in rows]
    require(1 <= s["lowest_enhanced_stream"] <= size and
            rates[s["lowest_enhanced_stream"]-1] == min(rates) == s["min_stream_enhanced_pct"],
            "wrong least enhanced stream")
    b = d["background"]
    interval = b["interval_ms"]
    planned = (d["seconds"]*1000-1)//interval+1 if interval else 0
    check_controls(d,planned)
    require(planned == b["planned"] == b["submitted"] == b["completed"] and b["steps"] == 8*planned and
            0 <= b["by_last_deadline"] <= planned and planned <= b["slices"] <= planned*8 and
            0 <= number(b["longest_no_progress_ms"]) <= (n-1)*10+30+.001,
            "background work mismatch")
    passed = all(x["ready_ms"] and x["ready_ms"]["n"] == n and x["enhanced_pct"] >= 99.9 and
                 x["ready_ms"]["p99"] <= 25 and x["missing"] == 0 for x in rows)
    require(d["ready_passed"] == (passed and b["by_last_deadline"] == planned), "wrong availability gate")
    first = rows[0]
    require(d["gap_observed"] == (first["queue_full"] > 0 and first["epoch"] > 2), "incorrect gap flag")
    stall = STALL_MS[d["scenario"]]
    if stall:
        require(first["stall_ms"] == stall and first["stall_frame"] == n//3, "wrong perturbation")
        if first["stall_observed"]:
            release = number(first["stall_end_ms"])
            require(release-first["stall_start_ms"] >= stall-.001, "stall shorter than requested")
        recovered = first["first_stable_frame"] is not None
        if recovered:
            require(first["stall_observed"] and n//3 < first["first_stable_frame"] <= n-10,
                    "recovery outside run")
            same(first["recovery_ms"], first["first_stable_frame"]*10+30-release, "recovery time")
        else:
            require(first["recovery_ms"] is None,"unobserved recovery must be null")
        require(d["recovered"] == (recovered and (d["scenario"] != "gap" or d["gap_observed"])),
                "wrong recovery verdict")
    else:
        require(d["recovered"] is None, "spurious recovery")
    m = d["memory"]
    require(m["units"] == "bytes" and m["growth_after_warmup"] == m["end_footprint"]-m["after_warmup_footprint"]
            and m["all_plan_workspace_bytes"] == size*m["plan_workspace_bytes_per_stream"] and
            m["sampled_peak_footprint"] == max(m["after_warmup_footprint"],m["end_footprint"],
                                              *(x["footprint"] for x in m["samples"])), "memory summary mismatch")
    require(d["trace_rows"] == (size*n if d["trace_enabled"] else 0), "wrong trace row count")
    if trace is not None:
        require(d["trace_enabled"], "no trace was recorded")
        replays = [Replay(row) for row in rows]
        for event in trace:
            require(event["run_id"] == d["run_id"] and 1 <= event["stream"] <= size,"wrong trace identity")
            replays[event["stream"]-1].accept(event,d)
        pooled = {k:Histogram() for k in DISTRIBUTIONS}
        for replay in replays:
            replay.check()
            for k, h in replay.hist.items():
                group = pooled[k]
                group.n += h.n
                group.total += h.total
                group.peak = max(group.peak,h.peak)
                group.bins.update(h.bins)
        for k, h in pooled.items():
            h.check(s[k], "pooled "+k)
    return dict(run_id=d["run_id"], scenario=d["scenario"], sessions=size, frames=n*size,
                trace_checked=trace is not None, ready_passed=d["ready_passed"],
                recovered=d["recovered"], energy_status=d.get("energy_status","not_recorded"))


def read(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("trace", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        with read(args.report) as f:
            data = json.load(f)
        if args.trace:
            with read(args.trace) as f:
                result = verify(data,(json.loads(line) for line in f))
        else:
            result = verify(data)
    except (KeyError, IndexError, OSError, EOFError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,allow_nan=False))


if __name__ == "__main__":
    main()
