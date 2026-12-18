"""Recompute TensorOps comparisons from raw per-command samples on M5 Pro."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median, mean

SOURCES = ["6537f232daf4a81a547d616c15237385d627242e7a1dfcfb3fa47dca52a08929",
           "75720c29ddae441eaf28dfefd5d7f9aec79cb4384a152c66e2e7a8766201a1de"]
MASKS = {"shader":0,"out_half":32,"gru_half":31,"all_half":63,"out_split":32,
         "df_split":28,"gru_split":31,"all_split":63,"enc_erb_split":3,
         "out_float":32,"gru_float":31,"all_float":63}
METHODS = {"accelerate_fp32","shader_fp32","shader_fp16","tensor_fp16","tensor_fp16_io"}

def check(ok, why):
    if not ok:
        raise ValueError(why)

def load(root, key):
    path=root/(key+".json")
    return json.loads(path.read_bytes() if path.exists() else gzip.decompress(Path(str(path)+".gz").read_bytes()))

def percentile(a,p):
    return sorted(a)[math.ceil(p*len(a))-1]

def valid(a,n):
    return len(a)==n and all(math.isfinite(x) and x>=0 for x in a)

def grid(d):
    check(d["rounds"]==35 and len(d["runs"])==43,"incomplete sweep")
    out=[]
    seen=set()
    for r in d["runs"]:
        m,k,n=r["m"],r["k"],r["batch"]
        check(n in (1,4,8,16,32,64,128,1024) and r["padded_batch"]==math.ceil(n/32)*32,"wrong padding")
        check(r["useful_flops"]==2*m*k*n and r["tensor_tile_flops"]==2*m*k*r["padded_batch"],"FLOPs")
        check({z["method"] for z in r["methods"]}==METHODS and len(r["methods"])==5,"missing method")
        seen.add((r["op"],n))
        methods=[]
        for z in r["methods"]:
            check(z["rounds"]==35,"sweep repetitions")
            for name in ("wall","cpu","gpu"):
                a=z[name+"_us"]
                if name=="gpu" and z["method"]=="accelerate_fp32":
                    check(not a and z["gpu_p50_us"] is None,"CPU reported GPU time")
                    continue
                check(valid(a,35) and percentile(a,.5)==z[name+"_p50_us"],"median mismatch")
            check(percentile(z["wall_us"],.95)==z["wall_p95_us"],"P95 mismatch")
            check(valid([z["fp32_max_abs"],z["matched_input_max_abs"]],2),"nonfinite error")
            methods.append({key:value for key,value in z.items() if not isinstance(value,list)})
        out.append({**r,"methods":methods})
    check(len(seen)==43,"repeated sweep case")
    return out

def audio(d,n,mode):
    paced=mode.endswith("paced")
    native=mode.startswith("float-")
    ticks=120 if paced else 56
    rounds=(4 if paced else 8) if native else (6 if paced else 9)
    expected=[k for k in MASKS if k=="shader" or
              (k.endswith("_float") if native else k.endswith("_split") or k.endswith("_half"))]
    paths=[p for p in expected if not (paced and p.endswith("_half"))]
    check(d["streams"]==n and d["ticks"]==ticks and d["rounds"]==rounds and
          d["input_sha256"]==SOURCES and d["paced"]==paced,"configuration mismatch")
    check([z["path"] for z in d["checks"]]==expected,"qualification order")
    check(len(d["trials"])==rounds*len(paths),"missing trials")
    results={p:[] for p in paths}
    for i,r in enumerate(d["trials"]):
        j,k=divmod(i,len(paths))
        key=paths[(j+k)%len(paths)]
        check(r["policy"]==key and r["round"]==j+1 and r["order"]==k+1,"unbalanced order")
        calls=ticks+1
        check(r["commands"]==calls and r["tensor_gru_calls"]==bin(MASKS[key]&31).count("1")*calls and
              r["tensor_out_calls"]==int(bool(MASKS[key]&32))*calls,"wrong TensorOps execution count")
        check(valid(r["gpu_us"],calls) and valid(r["hop_us"],calls),"trace count")
        check(math.isclose(r["process_cpu_ms"],r["user_ms"]+r["system_ms"],abs_tol=1e-6),"CPU accounting")
        check(r["duration_s"]>0 and abs(r["clock_delta_ms"])<20,"clock mismatch")
        if paced:
            check(valid(r["ready_ms"],ticks) and min(r["ready_ms"])>=9.99 and
                  r["duration_s"]>=ticks*.01-.001,"invalid paced clock")
        results[key].append(r)
    compact=[]
    for q in d["checks"]:
        key=q["path"]
        errors=[q[k] for k in ("max_state","max_projection","max_pcm","max_protected")]
        check(valid(errors,4) and q["samples"]==n*ticks*160 and q["mask"]==MASKS[key],"output count")
        check(q["passed"]==(max(errors[:2])<=2e-4 and max(errors[2:])<=5e-5),"accuracy gate mismatch")
        check(q["padded_columns"]==(32*math.ceil(n*(2 if q["split"] else 1)/32) if q["mask"] else 0),"panel padding")
        if key not in results: continue
        runs=results[key]
        check(all(r["pcm_sha256"]==q["pcm_sha256"] for r in runs),"PCM hash mismatch")
        row=dict(q,ticks=ticks,rounds=rounds,
                 gpu_us=median(mean(r["gpu_us"]) for r in runs),
                 wall_us=median(mean(r["hop_us"]) for r in runs),
                 cpu_ms_per_audio_s=median(r["process_cpu_ms"]*100/(n*ticks) for r in runs))
        if paced:
            row.update(ready_p99_ms=median(percentile(r["ready_ms"],.99) for r in runs),
                       late_frames=sum(sum(t>30 for t in r["ready_ms"])*n for r in runs))
        if paced and native:
            # Compare GRU placement first, then the additional output projection.
            ref="gru_float" if key=="all_float" else "shader"
            row["against"]=ref
            row["wall_saved_us_by_round"]=[
                mean(base["hop_us"])-mean(variant["hop_us"])
                for base,variant in zip(results[ref],runs)]
        compact.append(row)
    return compact

def audit(root):
    sweep=load(root,"sweep")
    check(sweep['chip']=="Apple M5 Pro","unexpected CPU")
    result=dict(device=sweep["chip"],os=sweep["os"],sweep=grid(sweep))
    modes={"hot":[1,4,8,12,16,32,64,128],"paced":[1,8,16,32,64,128]}
    if any(root.glob("float-hot-1.json*")):
        modes["float-hot"]=[1,8,16,32,64,128]
        modes["float-paced"]=[1,4,8,15,16,24,28,31,32,33,48,63,64,65,96,128]
    for mode,sizes in modes.items():
        result[mode]={}
        for n in sizes:
            d=load(root,f"{mode}-{n}")
            check(d["device"]==result["device"] and d["os"]==result["os"],"device mismatch")
            result[mode][str(n)]=audio(d,n,mode)
    return result

def production_widths(folder):
    from collections import Counter
    counts=Counter()
    for i in range(1,4):
        run=load(folder,str(i)+"-unified")
        widths={}
        for lane in run["lanes"]:
            first=lane["first_step"]
            if first["metal"]: widths[first["batch_id"]]=first["batch_size"]
            for frame in lane["trace"]:
                if frame[4]: widths[frame[8]]=frame[9]
        check(len(widths)==run["gpu_batches"] and sum(widths.values())==run["gpu_steps"],"batch ledger")
        counts.update(widths.values())
    return {"gpu_batches":sum(counts.values()),"max":max(counts),
            "histogram":dict(sorted(counts.items()))}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--continuous",type=Path)
    args=parser.parse_args()
    result=audit(args.directory)
    if args.continuous: result["observed"]=production_widths(args.continuous)
    print(json.dumps(result,indent=2,allow_nan=False))
