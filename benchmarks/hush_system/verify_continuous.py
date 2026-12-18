"""Recompute the continuous PRD trial from all lane histories and batch IDs."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re

if __package__:
    from .verify_async import SOURCE, OUTCOMES, integer, match, need, number, p99
else:
    from verify_async import SOURCE, OUTCOMES, integer, match, need, number, p99


PHASES = ("single", "ramp8", "ramp32", "peak64", "gpu_busy", "cpu_busy",
          "memory_busy", "fault", "recovery", "drop8", "single_tail")
LOADS = (1, 8, 32, 64, 64, 64, 64, 64, 64, 8, 1)
COUNTERS = ("cpu_steps", "gpu_steps", "cpu_batches", "gpu_batches", "gpu_failures",
            "gpu_recoveries", "gpu_takeovers", "rejected_steps", "deadline_dispatches")
COLUMNS = ["jitter_us", "push_ms", "ready_ms", "read_ms", "metal", "outcome",
           "valid", "max_abs_error", "batch_id", "batch_size", "decision_us",
           "wait_us", "execution_us", "remaining_us", "reason"]


def _audio(row, groups):
    # Streaks are per stream. Stage streaks start at zero at the stage boundary.
    totals, ready, reads = Counter(), [], []
    tails, rates = [], []
    peak, error = 0, 0.
    for frames in groups:
        need(frames, "empty stream window")
        times = []
        hits = streak = 0
        for f in frames:
            totals[f[5]] += 1
            hits += f[5] == "enhanced"
            streak = 0 if f[5] == "enhanced" else streak + 1
            peak = max(peak, streak)
            times.append(f[2])
            reads.append(f[3])
            error = max(error, f[7])
        rates.append(100.*hits/len(frames))
        tails.append(p99(times))
        ready.extend(times)
    for key in OUTCOMES:
        match(row, key, totals[key])
    match(row, "frames", len(ready))
    match(row, "enhanced_pct", 100.*totals["enhanced"]/len(ready))
    match(row, "longest_unenhanced", peak)
    match(row, "ready_p99_ms", p99(ready))
    match(row, "read_p99_ms", p99(reads))
    match(row, "max_abs_error", error)
    match(row, "max_stream_p99_ms", max(tails))
    match(row, "min_stream_enhanced_pct", min(rates))


def _interval(row, groups):
    _audio(row, groups)
    wall = number(row["end_ms"])-number(row["start_ms"])
    unix = 1000*(number(row["end_unix"])-number(row["start_unix"]))
    cpu = number(row["user_ms"]) + number(row["system_ms"])
    need(wall > 0 and cpu > 0 and abs(wall-unix)<10, "invalid measurement window")
    match(row,"wall_ms",wall)
    match(row,"cpu_ms_per_audio_s",cpu/(row["frames"]*.01))
    match(row,"average_cpu_cores",cpu/wall)
    match(row,"throughput_fps",row["frames"]*1000./wall)
    match(row,"goodput_fps",row["enhanced"]*1000./wall)


def _lane(lane, j, ticks, stop, batches):
    start, end = (0,11) if j==0 else (1,10) if j<8 else (2,9) if j<32 else (3,9)
    offset = int(f"{j:06b}"[::-1], 2)*10000//64
    for k,v in dict(stream=j+1, epoch=1, phase_us=offset, start_stage=start, end_stage=end).items():
        match(lane, k, v)
    trace = lane["trace"]
    need(len(trace)==ticks*(end-start), f"stream {j+1} length changed")
    last_id = -1

    def observe(metal, batch_id, width, decision, wait, execution, remaining, reason):
        nonlocal last_id
        need(type(metal) is bool and integer(batch_id)>last_id and 1<=integer(width)<=32,
             "duplicate or out-of-order batch")
        last_id = batch_id
        number(wait)
        number(execution)
        number(decision)
        need(remaining is None or type(remaining) in (int,float) and math.isfinite(remaining),
             "invalid deadline slack")
        need(isinstance(reason,str) and reason, "missing routing reason")
        desc = (metal,width,reason)
        entry = batches.setdefault(batch_id,[desc,0])
        need(entry[0]==desc, f"batch {batch_id} has conflicting dispatches")
        entry[1] += 1

    # The first hop has no audio, but consumes a slot. The last hop drains the tail.
    first = lane["first_step"]
    observe(first["metal"], *(first[k] for k in COLUMNS[8:]))
    seed = 0x85ebca6b + j
    last = (0.,0.,0.)
    for i,f in enumerate(trace):
        jitter,push,ready,read,metal,status,valid,error,*dispatch = f
        seed = (1664525*seed + 1013904223) & 0xffffffff
        need(integer(jitter)==(seed>>8)%551 and integer(valid)==160, "bad jitter or sample count")
        nxt = ((1664525*seed+1013904223) & 0xffffffff) >> 8
        next_jitter = nxt%551 if i+1<len(trace) else 0
        release = (start*ticks+i)*10 + offset/1000.
        clocks = tuple(release+number(x) for x in (push,ready,read))
        need(push>=jitter/1000 and read>=30 and ready>=10+next_jitter/1000 and
             all(a<=b<=stop+1e-5 for a,b in zip(last,clocks)), f"stream {j+1} clock at {i}")
        last=clocks
        need(status in OUTCOMES and (status=="enhanced")==(ready<=30), "wrong delivery")
        need(number(error)<=5e-5, "PCM tolerance exceeded")
        observe(metal,*dispatch)
    _audio(lane,[trace])


def verify(run):
    """Validate a continuous invocation without dropping late frames."""
    only, ms = run["cpu_only"], integer(run["stage_ms"])
    need(run["mode"]=="continuous" and type(only) is bool and 500<=ms<=5000 and ms%10==0,
         "invalid continuous scenario")
    need(run["device"]=="Apple M5 Pro" and run["os"] and run["input_sha256"]==SOURCE and
         run["trace_columns"]==COLUMNS, "unexpected hardware, input or schema")
    for key,value in dict(cpu_workers=1,batch_limit=32,hop_ms=10,deadline_ms=30,
                          max_wait_us=800,guard_us=1000).items():
        match(run,key,value)
    integer(run["busy_retries"])
    ticks=ms//10
    stages,lanes=run["stages"],run["lanes"]
    need(len(lanes)==64 and len(stages)==len(PHASES), "incomplete load sequence")
    hashes={l["input_sha256"] for l in lanes}
    need(len(hashes)==64 and all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),
         "missing or duplicate input")
    batches={}
    for j,lane in enumerate(lanes):
        _lane(lane,j,ticks,number(stages[-1]["end_ms"]),batches)
    need(sorted(batches)==list(range(1,len(batches)+1)), "batch sequence gap")
    _interval(run,[l["trace"] for l in lanes])
    need(run["accuracy_pass"] is True and run["frames"]==ticks*sum(LOADS), "invalid output")
    # The single worker commits in batch-ID order. The performance counters
    # use completion windows, whereas audio statistics use release windows.
    next_batch=1
    for k,phase in enumerate(stages):
        need(phase["name"]==PHASES[k] and phase["streams"]==LOADS[k], "invalid load stage")
        t0=number(phase["start_ms"])
        need(k*ms<=t0<(k+1)*ms and (k==0 or (t0==stages[k-1]["end_ms"] and
             phase["start_unix"]==stages[k-1]["end_unix"])), "gap in continuous timeline")
        groups=[]
        for l in lanes:
            if l["start_stage"]<=k<l["end_stage"]:
                offset=(k-l["start_stage"])*ticks
                groups.append(l["trace"][offset:offset+ticks])
        need(len(groups)==LOADS[k], "wrong number of streams")
        _interval(phase,groups)
        need(phase["fault_injected"] is (k==7 and not only), "misplaced fault injection")
        counts=Counter()
        size=integer(phase["cpu_batches"])+integer(phase["gpu_batches"])
        need(next_batch+size<=len(batches)+1, "unknown batch in stage")
        for batch in range(next_batch,next_batch+size):
            (metal,width,reason),seen=batches[batch]
            need(width==seen, "batch width does not match the submitted stream count")
            route="gpu" if metal else "cpu"
            counts[route+"_batches"]+=1
            counts[route+"_steps"]+=width
            if reason=="gpu_takeover":
                need(not metal, "takeover on the failed path")
                counts["gpu_takeovers"]+=width
                counts["gpu_failures"]+=1
        for key in ("gpu_takeovers","gpu_failures","gpu_batches","cpu_batches","gpu_steps","cpu_steps"):
            match(phase,key,counts[key])
        next_batch+=size
    need(next_batch==len(batches)+1, "unaccounted completed batches")
    for k in ("start_ms","start_unix","end_ms","end_unix"):
        need(run[k]==stages[0 if k.startswith("start") else -1][k], "incorrect time bounds")
    for key in ("user_ms","system_ms",*COUNTERS):
        match(run,key,sum((integer if key in COUNTERS else number)(p[key]) for p in stages))
    match(run,"max_batch",max(b[1] for b in batches.values()))
    need(run["cpu_steps"]+run["gpu_steps"]==run["frames"]+64 and
         run["deadline_dispatches"]<=len(batches), "bad step totals")
    need(run["fault_injected"] is (not only), "unexpected fault status")
    if only:
        need(run["gpu_available"] is False and
             all(run[key]==0 for key in COUNTERS if key.startswith("gpu_")), "GPU active in CPU-only run")
    else:
        need(run["gpu_available"] is True and stages[3]["gpu_steps"] and stages[4]["cpu_steps"]
             and run["gpu_failures"]==1 and run["gpu_recoveries"]==1 and run["gpu_takeovers"]>0
             and stages[8]["gpu_steps"] and run["max_batch"]>1, "incomplete device recovery trial")
    return True


def read(path):
    raw=path.read_bytes()
    data=json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    verify(data)
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--compare",type=Path,help="opposite-device trial with identical input")
    args=parser.parse_args()
    try:
        trial=read(args.archive)
        if args.compare:
            other=read(args.compare)
            need(other["cpu_only"]!=trial["cpu_only"] and other["stage_ms"]==trial["stage_ms"] and
                 [l["input_sha256"] for l in trial["lanes"]]==[l["input_sha256"] for l in other["lanes"]],
                 "unpaired trials")
        print(f"Verified {len(PHASES)} stages, {trial['frames']} frames, "
              f"{trial['fallback']} fallbacks, {trial['missing']} missing.")
    except (OSError,EOFError,KeyError,IndexError,TypeError,ValueError,OverflowError,ZeroDivisionError) as exc:
        parser.error(str(exc))
