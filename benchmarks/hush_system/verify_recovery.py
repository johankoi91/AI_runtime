"""Audit overload accounting and summarize fixed-rate and peak/drop workloads."""
import argparse
import json
import statistics
from pathlib import Path


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read(root, name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def check_counts(row, total):
    need(row["frames"] == total == row["enhanced"]+row["fallback"]+row["missing"], "frames")
    need(row["missing"] == 0, "missing delivery")


def check_steps(r, total, streams):
    need(r["cpu_steps"] + r["gpu_steps"] == total + streams, "unaccounted state transition")
    need(r["gpu_failures"] == r["gpu_takeovers"] == 0, "device failure in load test")
    if "catchup_batches" in r:
        b = r["catchup_batches"]
        need(0 <= r["catchup_gpu_batches"] <= min(b, r["gpu_batches"]), "GPU catch-up batches")
        need(b <= r["catchup_steps"] <= b*r["batch_limit"], "catch-up steps")
        need(r["catchup_steps"] <= total + streams, "catch-up count")


def check_drop(r):
    n, high = r["base"], r["peak"]
    ticks = r["seconds"] * 100
    lo = ticks//3
    hi = 2*ticks//3
    total = ticks*n+(hi-lo)*(high-n)
    check_steps(r, total, high)
    check_counts(r["total"], total)
    for k, frames in (("before", lo*n), ("peak_load", (hi-lo)*high),
                      ("after", (ticks-hi)*n), ("last_second", 100*n)):
        check_counts(r[k], frames)
    need(r["total"]["fallback"] == sum(r[k]["fallback"] for k in
         ("before","peak_load","after")), "fallback totals")
    need(r["drained"] and not r["out_of_order"], "queue did not drain in order")
    need(r["max_pcm_error"] <= 5e-5 and r["oracle_samples"] == min(n,3)*ticks*160, "CPU reference")
    need(r["window_ms"] == 1000 and r["recovered"] == (r["recovery_ms"] is not None), "window")
    if r["recovered"]:
        need(0 <= r["recovery_ms"] <= (ticks-hi+3)*10-999, "recovery interval")


def summary(root):
    entries = read(root,"capacity")
    need([r["streams"] for r in entries] == [640,768,896,1024], "load coverage")
    for r in entries:
        need(r["ticks"] == 3000 and r["batch_limit"] == 128 and r["level"] == 5
             and r["scenario"] == "stagger", "wrong protocol")
        check_counts(r, r["streams"]*3000)
        check_steps(r, r["frames"], r["streams"])
        need(len(r["late_by_third"]) == 3 and sum(r["late_by_third"]) == r["fallback"], "release windows")
        need(r["gpu_batches"] == r["residency_batches"][4], "nonresident GPU")
    result = {"capacity": {r["streams"]: {"enhanced_pct":r["enhanced"]*100/r["frames"],
              "fallback":r["fallback"],"last_20_s_late":sum(r["late_by_third"][1:]),
              "p99_ms":r["ready_p99_ms"],"cpu_ms_per_audio_s":r["cpu_ms_per_audio_s"]} for r in entries}}
    for name in ("recovery-old","recovery-new"):
        group = read(root,name)
        need(len(group)==3, "three trials required")
        for r in group:
            check_drop(r)
            need((r["base"],r["peak"],r["seconds"],r["busy_ms"],r["batch_limit"]) ==
                 (128,768,9,120,128), "different workloads")
            need(r["pending_at_release"] > 0, "no backlog")
        # Do not discard a censored trial when reporting the recovery time.
        times = [r["recovery_ms"] for r in group]
        result[name] = dict(times_ms=times, median_ms=None if None in times else statistics.median(times),
            total_fallback=sum(r["total"]["fallback"] for r in group),
            after_fallback=sum(r["after"]["fallback"] for r in group),
            peak_queues=[r["max_queue"] for r in group],
            cpu_ms_per_audio_s=statistics.median(r["cpu_ms_per_audio_s"] for r in group))
    spikes = read(root,"spikes")
    need([r["busy_ms"] for r in spikes]==[0,300], "spike coverage")
    for r in spikes:
        check_drop(r)
        need((r["base"],r["peak"],r["seconds"],r["batch_limit"]) == (128,1024,30,128), "spike protocol")
    result["spikes_ms"] = [r["recovery_ms"] for r in spikes]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dest = args.root/"summary.json"
    output = json.dumps(summary(args.root), allow_nan=False, indent=2)+"\n"
    if args.verify:
        need(dest.read_text()==output, "stored summary mismatch")
    else:
        dest.write_text(output)
    print(output)
