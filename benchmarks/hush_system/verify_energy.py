"""Check complete synchronized hops and reproduce device power integration."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(folder, name):
    f = folder / name
    return f.read_bytes() if f.exists() else gzip.decompress(Path(str(f)+".gz").read_bytes())


def audit(folder, name, rail):
    rows = json.loads(load(folder, name+".json"))["runs"]
    recorded = json.loads(load(folder, name+"-power.json"))["rows"]
    samples = [json.loads(line) for line in load(folder, rail+".jsonl").splitlines()]
    policies = {}
    need(len(rows)==len(recorded)>0, "missing trials")
    for i,(r,p) in enumerate(zip(rows, recorded)):
        key = r["policy"]
        t0,t1 = r["start_unix"],r["end_unix"]
        need(t0<t1 and abs(t1-t0-r["duration_s"])<.01, "clock mismatch")
        need((key,r["round"])==(p["policy"],p["round"]), "power order")
        ss = [a for a in samples if a["valid"] and a["start"]>=t0+.12 and a["end"]<=t1-.12]
        total = sum(a["end"]-a["start"] for a in ss)
        need(len(ss)==p["samples"]>=3 and total>=.55*(t1-t0), "power coverage")
        for k in ("cpu_mw","gpu_mw","ane_mw","combined_mw"):
            mw = sum(a[k]*(a["end"]-a["start"]) for a in ss)/total
            need(mw>=0 and math.isclose(mw,p[k],abs_tol=.0001), "rail mismatch")
        if name=="ane":
            if key!="idle":
                need(r["complete"] and r["calls"]>0 and r["accuracy_pass"]==(r["max_abs_error"]<=5e-5),
                     "invalid ANE result")
            continue
        study = name.startswith('trial')
        n = r["streams"]
        ready = sorted(r["ready_ms"])
        frames = n * len(ready)
        automatic = name.startswith("auto")
        order = ["neon","auto"] if automatic else ["scalar_dft","neon","neon_metal"]
        if study:
            order = ["auto","vdsp_cpu","vdsp_df","vdsp_all"]
            need(len(ready)==300 and r["five_gru_commands"]==r["steps"]*int(key=="vdsp_all")
                 and math.isclose(r["average_cpu_cores"],r["process_cpu_ms"]/(1000*r["duration_s"])),
                 "incorrect CPU or full graph count")
        need(r["round"]==i//len(order)+1 and r["order"]==i%len(order)+1 and
             key==order[(r["round"]+r["order"]-2)%len(order)],"unbalanced order")
        need(n==int(name[5:] if study else name[4:]) and r["frames"]==frames and len(ready)==r["steps"]-1
             and ready[0]>=9.99 and all(math.isfinite(v) for v in ready), "invalid hops")
        need(ready[math.ceil(.99*len(ready))-1]==r["ready_p99_ms"] and
             n*sum(t>30 for t in ready)==r["late_frames"],"deadline mismatch")
        need(max(r["raw_error"],r["protected_error"])<=5e-5, "PCM error")
        gpu = key in ("neon_metal","vdsp_df","vdsp_all") or (key=="auto" and n in (8,32))
        need(r["gpu_commands"]==r["steps"]*int(gpu) and (r["gpu_us"]>0)==gpu, "wrong path")
        cpu = (r["user_ms"]+r["system_ms"])*100/frames
        need(math.isclose(cpu,r["cpu_ms_per_audio_s"]), "CPU mismatch")
        policies.setdefault(key,[]).append([cpu,r["ready_p99_ms"],p["combined_mw"],
            p["combined_mw"]*r["duration_s"]*100/frames,r["late_frames"],r["gpu_commands"]])
    if name=="ane":
        return {"windows":len(rows)}
    need(len(rows)==len(order)*(4 if study else 3) and len({r["frames"] for r in rows})==1,"incomplete series")
    return {key:dict(zip(("cpu_ms_per_audio_s","p99_ms","combined_mw","mj_per_audio_s",
                         "late_frames","gpu_commands"),
                         (round(median(col),4) if j<4 else sum(col) for j,col in enumerate(zip(*vals)))))
            for key,vals in policies.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--cpu-study",action="store_true")
    args=parser.parse_args()
    if args.cpu_study:
        data={k:audit(args.folder,k,"rails") for k in ("trial1","trial8","trial32")}
        print(json.dumps(data,indent=2,allow_nan=False))
        raise SystemExit(0)
    data={k:audit(args.folder,k,"auto-rails" if k.startswith("auto") else "rails")
          for k in ("sync1","sync8","sync32","ane","auto1","auto8","auto32")}
    print(json.dumps(data,indent=2,allow_nan=False))
