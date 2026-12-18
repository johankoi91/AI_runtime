"""Audit raw Hush/Core ML records, including failures, before reporting timings."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import mean,median

SIZES = [1,4,8,16,32,64,128]
MAIN = ["shader","enc","dec","both","rnn","full"]
CONTROL = ["enc_cpu","dec_cpu","rnn32","mlenc","mldec","batch_enc","batch_dec","rnn_cpu"]
SOURCES = ["6537f232daf4a81a547d616c15237385d627242e7a1dfcfb3fa47dca52a08929",
           "75720c29ddae441eaf28dfefd5d7f9aec79cb4384a152c66e2e7a8766201a1de"]

def require(ok, why):
    if not ok:
        raise ValueError(why)

def same(value,target):
    require(math.isfinite(value) and math.isclose(value,target,rel_tol=1e-7,abs_tol=1e-5),
            f"metric mismatch {value} vs {target}")

def content(path):
    if path.exists():return path.read_bytes()
    return gzip.decompress(Path(str(path)+'.gz').read_bytes())

def read(folder,key):
    return json.loads(content(folder/(key+'.json')))

def q(values,p):
    return sorted(values)[math.ceil(p*len(values))-1]

def finite(values):
    return all(math.isfinite(x) and x>=0 for x in values)

def scan(raw):
    result=[]
    seen=set()
    for row in raw["rows"]:
        require(row["ok"] and len(row["rounds"])==4,"scan failure")
        identity=tuple(row[k] for k in ("part","layout","batch","precision","units"))
        seen.add(identity)
        wall=[]
        cpu=0
        err=0.
        for r in row["rounds"]:
            require(len(r["wall_us"])==r["calls"]==12 and finite(r["wall_us"]),"timing")
            wall+=r["wall_us"];cpu+=r["cpu_us"]
            require(set(r["by_output"])==set(row["outputs"]) and finite(r["by_output"].values()),"tensor")
            err=max(err,max(r["by_output"].values()))
        same(row["wall_p50_us"],q(wall,.5))
        same(row["cpu_us_per_call"],cpu/len(wall))
        same(row["max_abs_error"],err)
        require(row["accuracy_pass"]==(err<=2e-4),"graph gate")
        result.append(dict(zip(("part","layout","batch","precision","units"),identity),
                           wall_us=q(wall,.5),cpu_us=cpu/len(wall),error=err,passed=err<=2e-4))
    expected={(p,l,n,f,u) for p in ("stem","enc","dec") for l in ("tile","batch") for n in SIZES
              for f in ("fp32","fp16") for u in ("cpuOnly","cpuAndNeuralEngine")}
    require(seen==expected and len(result)==len(expected),"incomplete scan")
    return result

def aligned(folder,key,d):
    samples=[json.loads(l) for l in content(folder/(key+'.jsonl')).splitlines() if l.strip()]
    recorded=read(folder,key+'-power')["rows"]
    require(len(recorded)==len(d["runs"]),"lost windows")
    result=[]
    for r,z in zip(d["runs"],recorded):
        start,end=r["start_unix"],r["end_unix"]
        require(abs(end-start-r['duration_s'])<.015 and z["policy"]==r["policy"] and
                z["round"]==r["round"],"misaligned timestamps")
        good=[s for s in samples if s["valid"] and s["start"]>=start+.12 and s["end"]<=end-.12]
        width=sum(s["end"]-s["start"] for s in good)
        require(len(good)==z["samples"]>=3 and width>0,"incomplete power sampling")
        same(width,z["seconds"])
        for name in ("cpu_mw","gpu_mw","ane_mw","combined_mw"):
            same(z[name],sum(s[name]*(s["end"]-s["start"]) for s in good)/width)
        same(r['process_cpu_ms'],r['user_ms']+r['system_ms'])
        result.append(dict(z,coverage=width/(end-start)))
    return result

def preferred(m):
    counts=m["plan"].get("preferred_counts",{})
    return " / ".join(f"{name} × {counts[k]}" for name,k in [
        ("ANE","MLNeuralEngineComputeDevice"),("CPU","MLCPUComputeDevice"),
        ("GPU","MLGPUComputeDevice"),("未知","unknown")] if counts.get(k)) or "无计划"

def probes(folder):
    d=read(folder,'placement')
    result=[]
    require(len(d["runs"])==37 and len(d["models"])==36,"placement sweep incomplete")
    for r,z in zip(d["runs"],aligned(folder,"placement",d)):
        name=r["policy"];calls=r["calls"]
        if name!="idle":
            require(calls>0 and d["models"][name]["calls"]==calls+8,"incomplete calls")
            same(r['mean_us'],r['duration_s']*1e6/calls)
            same(r['cpu_us'],r['process_cpu_ms']*1000/calls)
        result.append(dict(path=name,wall_us=r.get("mean_us",0),cpu_us=r.get("cpu_us",0),
                    ane_mw=z["ane_mw"],gpu_mw=z["gpu_mw"],coverage=z["coverage"],
                    plan=preferred(d["models"][name]) if calls else "—"))
    return result

def paired(folder):
    d=read(folder,"dual")
    grouped={}
    require(len(d["runs"])==28 and d["width"]==32,"pair count")
    for r,z in zip(d["runs"],aligned(folder,"dual",d)):
        if r["calls"]:
            same(r["wall_us"],r["duration_s"]*1e6/r["calls"])
            same(r["cpu_us_per_iteration"],r["process_cpu_ms"]*1000/r["calls"])
        require(r["consistent"] and r["same_path_drift"]<=2e-4 and r["gpu_drift"]<=2e-4,"unstable output")
        grouped.setdefault(r["policy"],[]).append((r,z))
    require(len(grouped)==14,"pair labels")
    for unit in ["cpu","ane","gpu"]:
        for (a,_),(b,_) in zip(grouped[unit+"_serial"],grouped[unit+"_overlap"]):
            require(a['round']==b['round'] and a['calls']==a['gpu_calls']==a['ml_calls']==b['calls']
                    ==b['gpu_calls']==b['ml_calls'] and a['e3_sha256']==b['e3_sha256'],"paired work differs")
    rows=[]
    for name,g in grouped.items():
        require([r["round"] for r,z in g]==[1,2],"round order")
        rows.append(dict(path=name,wall_us=mean(r["wall_us"] for r,z in g),
            cpu_us=mean(r["cpu_us_per_iteration"] for r,z in g),p99_us=mean(r["p99_us"] for r,z in g),
            ane_mw=mean(z["ane_mw"] for r,z in g),gpu_mw=mean(z["gpu_mw"] for r,z in g),
            max_abs=max(r["max_abs"] for r,z in g),min_coverage=min(z["coverage"] for r,z in g)))
    return rows

def verify_audio(d,n,mode):
    ticks,rounds,paths={"hot":(64,3,MAIN+CONTROL),"paced":(150,3,MAIN),
                        "soak":(3000,1,["shader","enc","dec","rnn","full"])}[mode]
    paced=mode!="hot"
    require(d["device"]=="Apple M5 Pro" and d["inputs"]==SOURCES and d["streams"]==n and
            d["ticks"]==ticks and d["rounds"]==rounds and d["paced"]==paced,"audio configuration")
    counts=Counter()
    require(len(d["runs"])==len(paths)*rounds and set(d["checks"])==set(paths),"audio cases")
    for i,r in enumerate(d["runs"]):
        a,b=divmod(i,len(paths))
        name=paths[(a+b)%len(paths)]
        require(name==r["policy"] and r["round"]==a+1 and r["order"]==b+1,"run order")
        counts[name]+=1
        c=d["checks"][name]
        require(r["identical"] and r["sha256"]==c["sha256"] and r["wet_sha256"]==c["wet_sha256"],
                "PCM mismatch")
        require(c["samples"]==n*ticks*160 and finite([c["state"],c["projection"],c["raw"],c["protected"]]),"sample count")
        require(c["pass"]==(max(c["state"],c["projection"])<=2e-4 and
                            max(c["raw"],c["protected"])<=5e-5),"accuracy mismatch")
        require(len(r["wall_us"])==len(r["gpu_us"])==ticks+1 and finite(r["wall_us"]) and
                finite(r["gpu_us"]),"invalid timing")
        expected=(ticks+1)*({"shader":0,"both":2,"full":3}.get(name,1))
        require(r["coreml_calls"]==expected and r["metal_commands"]==(0 if name.startswith("rnn") or
                name=="full" else ticks+1),"engine count mismatch")
        same(r["process_cpu_ms"],r["user_ms"]+r["system_ms"])
        same(r["cpu_ms_per_audio_s"],r["process_cpu_ms"]*100/(n*ticks))
        if paced:
            require(len(r["ready_ms"])==ticks and finite(r["ready_ms"]) and min(r["ready_ms"])>=9.99,
                    "invalid readiness")
    require(sum(v['calls'] for v in d['models'].values())==
        sum((1+rounds)*(ticks+1)*k+6*rounds*k for k in
            ({"shader":0,"both":2,"full":3}.get(name,1) for name in paths)),"Core ML call count")
    results=[]
    for name in paths:
        c=d["checks"][name]
        group=[r for r in d["runs"] if r["policy"]==name]
        row=dict(path=name,passed=c["pass"],cpu_ms_per_audio_s=median(r["cpu_ms_per_audio_s"] for r in group),
                 wall_us=median(mean(r["wall_us"]) for r in group),**{k:c[k] for k in ("state","projection","raw","protected")})
        if paced:
            row.update(ready_p99_ms=median(q(r["ready_ms"],.99) for r in group),
                       late_frames=n*sum(sum(v>30 for v in r["ready_ms"]) for r in group))
        results.append(row)
    return results

def audit(root):
    source=read(root,"scan")
    d=dict(device=source["device"],os=source["os"],scan=scan(source),placement=probes(root),
           dual=paired(root))
    for mode,sizes in [("hot",SIZES),("paced",[1,8,32,64,128])]:
        d[mode]={str(n):verify_audio(read(root,f"{mode}-{n}"),n,mode) for n in sizes}
    soak=read(root,"soak")
    d["soak"]=verify_audio(soak,64,"soak")
    for r,z in zip(d["soak"],aligned(root,"soak",soak)):
        r.update(ane_mw=z["ane_mw"],gpu_mw=z["gpu_mw"],coverage=z["coverage"])
    control=read(root,"control")
    require(len(control)==42 and len({r['package'] for r in control})==42,"incomplete CPU controls")
    peak=max(max(row['errors'].values()) for row in control)
    require(peak<=2e-4 and all(finite(row['errors'].values()) for row in control),"conversion drift")
    d["export_control"]=dict(cases=len(control),max_error=peak)
    return d

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.folder),indent=2,allow_nan=False))
