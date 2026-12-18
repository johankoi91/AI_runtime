"""Audit six paired production runs. Count each batch once, including priming."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import re
from statistics import mean, median

LOADS = [1,8,15,24,28,31,32,33,48,63,64,65,96,128,33,32,8,1]
TENSOR = {"tensor_gru":{31,32,48,63,64}, "tensor_full":{96,128}}
PLANS = ("cpu","shader","tensor_gru","tensor_full")
SOURCES = ["6537f232daf4a81a547d616c15237385d627242e7a1dfcfb3fa47dca52a08929",
           "75720c29ddae441eaf28dfefd5d7f9aec79cb4384a152c66e2e7a8766201a1de"]
EVENTS = ("enhanced","fallback","missing")
COUNTERS = ("gpu_failures","gpu_takeovers","tensor_failures","tensor_recoveries","rejected_steps")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    need(type(x) in (int,float) and math.isfinite(x) and x>=0,"invalid timing")
    return x


def count(x):
    need(type(x) is int and x>=0,"invalid count")
    return x


def match(row, key, expected):
    if type(expected) is int:
        ok=count(row[key])==expected
    else:
        ok=math.isclose(number(row[key]),expected,rel_tol=1e-8,abs_tol=1e-7)
    need(ok, f"{key} does not match the trace ({row[key]} vs {expected})")


def p99(values):
    return sorted(values)[(99*len(values)+99)//100-1]


def audio(row, groups):
    ready,reads,tails,rates=[],[],[],[]
    longest=0
    peak=0.
    totals=Counter()
    for group in groups:
        times=[]
        hits=streak=0
        for _,r,read,err,_,outcome in group:
            ready.append(r)
            reads.append(read)
            times.append(r)
            peak=max(peak,err)
            totals[outcome]+=1
            hits+=outcome=="enhanced"
            streak=0 if outcome=="enhanced" else streak+1
            longest=max(streak,longest)
        tails.append(p99(times))
        rates.append(100.*hits/len(times))
    for key in EVENTS:
        match(row,key,totals[key])
    match(row,"frames",len(ready))
    match(row,"enhanced_pct",100.*totals["enhanced"]/len(ready))
    match(row,"min_stream_enhanced_pct",min(rates))
    match(row,"longest_unenhanced",longest)
    match(row,"ready_p99_ms",p99(ready))
    match(row,"max_stream_p99_ms",max(tails))
    match(row,"read_p99_ms",p99(reads))
    match(row,"max_abs_error",peak)


def interval(row, groups, batches):
    audio(row,groups)
    wall=number(row["end_ms"])-number(row["start_ms"])
    elapsed=(number(row["end_unix"])-number(row["start_unix"]))*1000
    cpu=number(row["user_ms"])+number(row["system_ms"])
    need(wall>0 and abs(elapsed-wall)<10 and cpu>0,"bad clock or CPU interval")
    match(row,"wall_ms",wall)
    match(row,"average_cpu_cores",cpu/wall)
    match(row,"cpu_ms_per_audio_s",cpu*100/row["frames"])
    match(row,"goodput_fps",row["enhanced"]*1000./wall)
    match(row,"throughput_fps",row["frames"]*1000./wall)
    counts,steps=Counter(),Counter()
    for batch in batches:
        counts[batch[2]]+=1
        steps[batch[2]]+=batch[1]
    for plan in PLANS:
        match(row,plan+"_batches",counts[plan])
        match(row,plan+"_steps",steps[plan])
    match(row,"gpu_batches",len(batches)-counts["cpu"])
    match(row,"gpu_steps",sum(steps.values())-steps["cpu"])
    match(row,"gpu_us",sum(x[3] for x in batches))
    match(row,"gpu_batch_wall_us",sum(x[4] for x in batches if x[2]!="cpu"))
    match(row,"max_batch",max((x[1] for x in batches),default=0))


def verify(d):
    need(d["device"]=="Apple M5 Pro" and d["mode"]=="cooperation" and d["input_sha256"]==SOURCES,
         "unexpected input or device")
    need(d["trace_columns"]==["push_ms","ready_ms","read_ms","error","batch_id","outcome"] and
         d["batch_columns"]==["batch_id","width","plan","gpu_us","execution_us","decision_us"],
         "schema mismatch")
    ticks=count(d["ticks"])
    need(8<=ticks<=200 and d["accuracy_pass"] is True and number(d["max_abs_error"])<=5e-5,
         "clip length or numerical gate failed")
    need(type(d["shader_only"]) is bool and d["gpu_available"] is True,"GPU unavailable")
    for k,v in dict(cpu_workers=1,batch_limit=128,hop_ms=10,deadline_ms=30,
                    max_wait_us=800,guard_us=1000).items():
        match(d,k,v)
    count(d["busy_retries"])
    lanes,stages,batches=d["lanes"],d["stages"],d["batches"]
    need(len(lanes)==128 and len(stages)==len(LOADS) and batches,"incomplete test")
    for i,(bid,width,plan,gpu,wall,decision) in enumerate(batches,1):
        need(count(bid)==i and 1<=count(width)<=128 and plan in PLANS,"invalid batch")
        need(number(wall)>0 and number(decision)>=0 and number(gpu)<=wall+10,"invalid batch time")
        if plan=="cpu":
            need(gpu==0,"GPU time charged to CPU")
        if plan in TENSOR:
            need(not d["shader_only"] and width in TENSOR[plan],f"unqualified {plan} width {width}")
    uses=Counter()
    by_width=defaultdict(list)
    published={}
    for j,lane in enumerate(lanes):
        indices=[i for i,n in enumerate(LOADS) if j<n]
        first,end=indices[0]*ticks,(indices[-1]+1)*ticks
        for key,value in dict(stream=j+1,epoch=2,first_tick=first,end_tick=end).items():
            match(lane,key,value)
        need(re.fullmatch(r"[0-9a-f]{64}",lane["input_sha256"]),"bad lane digest")
        trace=lane["trace"]
        need(len(trace)==end-first,"wrong lane length")
        last=count(lane["first_batch"])
        need(1<=last<=len(batches),"invalid priming batch")
        uses[last]+=1
        prev=[0.,0.,0.]
        for k,(push,ready,read,err,bid,outcome) in enumerate(trace):
            need(last<count(bid)<=len(batches),"batch id did not advance")
            uses[bid]+=1
            last=bid
            w=batches[bid-1][1]
            need(number(push)>=0 and number(ready)>=9.999 and number(read)>=29.999 and
                 number(err)<=5e-5 and outcome in EVENTS,"invalid delivery")
            need(outcome==("enhanced" if ready<=30.000001 else "fallback"),"wrong playout choice")
            times=[(first+k)*10+x for x in (push,ready,read)]
            need(all(a<=b+1e-6 and b<=d["end_ms"]+.001 for a,b in zip(prev,times)),
                 "non-monotone stream clocks")
            prev=times
            published[bid]=min(published.get(bid,math.inf),times[1])
            by_width[w].append(ready)
        audio(lane,[trace])
    need(len({l["input_sha256"] for l in lanes})==128,"duplicate stream inputs")
    need(all(uses[bid]==width for bid,width,*_ in batches),"batch width differs from frame ledger")
    need(sum(uses.values())==ticks*sum(LOADS)+128,"missing steps")
    stamps=[published[k] for k in sorted(published)]
    need(stamps==sorted(stamps),"out-of-order publication by single worker")
    interval(d,[l["trace"] for l in lanes],batches)
    cursor=0
    for i,(r,n) in enumerate(zip(stages,LOADS)):
        match(r,"stage",i)
        match(r,"streams",n)
        need(i*ticks*10<=r["start_ms"]<(i+1)*ticks*10,"stage did not start in its window")
        for suffix in ("ms","unix"):
            need(r["start_"+suffix]==(stages[i-1]["end_"+suffix] if i else d["start_"+suffix]),
                 "gap between stages")
            if i==len(LOADS)-1:
                need(r["end_"+suffix]==d["end_"+suffix],"end of trace mismatch")
        groups=[]
        for l in lanes[:n]:
            start=i*ticks-l["first_tick"]
            groups.append(l["trace"][start:start+ticks])
        stop=cursor+count(r["gpu_batches"])+count(r["cpu_batches"])
        interval(r,groups,batches[cursor:stop])
        cursor=stop
    need(cursor==len(batches),"unassigned batch")
    for key in ("user_ms","system_ms",*COUNTERS):
        match(d,key,sum((count if key in COUNTERS else number)(r[key]) for r in stages))
    need(d["rejected_steps"]==0,"completed test had rejected samples")
    samples=defaultdict(list)
    for b in batches:
        samples[b[1]].append(b)
    result={}
    for w,group in samples.items():
        gpu=[b[3] for b in group if b[2]!="cpu"]
        result[w]=dict(batches=len(group),plan_batches=dict(Counter(b[2] for b in group)),
                       gpu_us=mean(gpu) if gpu else None,execution_us=mean(b[4] for b in group),
                       ready_p99_ms=p99(by_width[w]) if by_width[w] else None)
    return result


def compare(auto,shader):
    def summarize(rows):
        if not rows:
            return None
        keys=("cpu_ms_per_audio_s","average_cpu_cores","ready_p99_ms","read_p99_ms",
              "max_stream_p99_ms","goodput_fps","gpu_us","execution_us","gpu_batch_wall_us")
        d={"rounds":len(rows)}
        for key in keys:
            values=[r[key] for r in rows if r.get(key) is not None]
            if values:
                d[key]=round(median(values),6)
        for key in ("frames","enhanced","fallback","missing","batches",
                    "cpu_batches","gpu_batches","shader_batches","tensor_gru_batches","tensor_full_batches"):
            if key in rows[0]: d[key]=sum(r[key] for r in rows)
        if "plan_batches" in rows[0]:
            d["plan_batches"]=dict(sum((Counter(r["plan_batches"]) for r in rows),Counter()))
        if "max_abs_error" in rows[0]:
            d["max_abs_error"]=max(r["max_abs_error"] for r in rows)
        return d
    a,b=summarize(auto),summarize(shader)
    changes={}
    if a and b and a["rounds"]==b["rounds"]==3:
        for k in ("cpu_ms_per_audio_s","gpu_us","execution_us","gpu_batch_wall_us","ready_p99_ms"):
            if k in a and b.get(k): changes[k]=round(100*(a[k]/b[k]-1),3)
    return {"auto":a,"shader":b,"change_pct":changes}


def report(folder):
    trials={"auto":[],"shader":[]}
    sizes=defaultdict(lambda:{"auto":[],"shader":[]})
    seen=set()
    bounds=[]
    for index in (1,2,3):
        for mode,rows in trials.items():
            path=folder/f"{index}-{mode}.json.gz"
            try:
                with gzip.open(path,"rt",encoding="utf-8") as f:
                    data=json.load(f)
                need(data["shader_only"] is (mode=="shader"),"control label mismatch")
                by_width=verify(data)
            except (OSError,KeyError,TypeError,ValueError,IndexError,OverflowError) as exc:
                raise ValueError(f"{path.name} {exc}") from exc
            seen.add((data["ticks"],data["os"],tuple(l["input_sha256"] for l in data["lanes"])))
            bounds.append((data["start_unix"],data["end_unix"]))
            rows.append({k:v for k,v in data.items() if k not in ("lanes","batches")})
            for w,item in by_width.items(): sizes[w][mode].append(item)
    need(len(seen)==1,"different inputs or schedules")
    bounds.sort()
    need(all(a[1]<=b[0] for a,b in zip(bounds,bounds[1:])),"overlapping trials")
    return dict(device="Apple M5 Pro",os=trials["auto"][0]["os"],ticks=trials["auto"][0]["ticks"],
                scope="Medians of per-trial timings. Counts are totals. Stage CPU/GPU cover clock intervals; "
                      "audio follows releases. Actual widths use one entry per executed batch. "
                      "Width GPU us is the mean per GPU command, execution us the mean per batch. "
                      "Width P99 covers associated output frames. No CPU apportionment by batch.",
                whole=compare(**trials),
                stages=[dict(stage=i,streams=n,**compare(
                    *[[r["stages"][i] for r in group] for group in trials.values()]))
                    for i,n in enumerate(LOADS)],
                widths={str(w):compare(**sizes[w]) for w in sorted(sizes)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    try:
        print(json.dumps(report(cli.parse_args().directory),indent=2,allow_nan=False))
    except (OSError,ValueError,TypeError,KeyError) as e:
        raise SystemExit(str(e)) from e
