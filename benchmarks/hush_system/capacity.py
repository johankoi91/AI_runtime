"""Repeat the fixed-worker Hush capacity experiment and audit every session."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

SCHEDULE = [(128,60), (144,60), (160,90), (144,60), (128,60)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(data, name, n, seconds):
    ticks = seconds * 100
    streams, summary, bg = data["streams"], data["summary"], data["background"]
    require(data["run_id"] == name and data["device"] == "Apple M5 Pro" and
            data["backend"] == "cpu-planned" and data["scenario"] == "steady" and
            data["sessions"] == n and data["seconds"] == seconds and data["planned_ticks"] == ticks and
            data["cpu_workers"] == 4 and not data["precise_clock"] and not data["adaptive_workers"] and
            data["budget_ms"] == 30 and data["hop"] == 160 and data["rate"] == 16000 and
            data["energy_status"] != "disabled", "unexpected test configuration")
    require(len(streams) == n and {s["id"] for s in streams} == set(range(1,n+1)), "wrong stream IDs")
    failed, p99s, rates = [], [], []
    for s in streams:
        counts = [s[k] for k in ("enhanced","fallback","missing")]
        require(all(type(v) is int and v >= 0 for v in counts) and
                sum(counts) == s["frames"] == ticks, "delivery mismatch")
        rate = 100. * s["enhanced"] / ticks
        require(math.isclose(rate,s["enhanced_pct"]), "wrong enhancement rate")
        ready = s["ready_ms"] or {"n":0,"p99":0}
        require(0 <= ready["n"] <= ticks and math.isfinite(ready["p99"]), "bad histogram")
        rates.append(rate)
        p99s.append(ready["p99"])
        if ready["n"] != ticks or s["missing"] or rate < 99.9 or ready["p99"] > 25:
            failed.append(s["id"])
    for key in ("frames","fallback","missing","enhanced","queue_full","resets"):
        require(sum(s[key] for s in streams) == summary[key], "incorrect sum of "+key)
    require(math.isclose(min(rates),summary["min_stream_enhanced_pct"]) and
            math.isclose(max(p99s),summary["max_stream_p99_ms"]) and
            max(s["longest_fallback"] for s in streams) == summary["longest_fallback"],
            "worst-session mismatch")
    planned = seconds * 50
    require(bg["interval_ms"] == 20 and bg["planned"] == bg["submitted"] == bg["completed"] == planned
            and bg["steps"] == planned*8 and 0 <= bg["by_last_deadline"] <= planned, "background accounting")
    passed = not failed and bg["by_last_deadline"] == planned
    require(data["ready_passed"] == passed, "gate mismatch")
    return dict(run_id=name, sessions=n, seconds=seconds, passed=passed, failed_streams=failed,
                min_enhanced_pct=min(rates), max_stream_p99_ms=max(p99s), frames=summary["frames"],
                fallback=summary["fallback"], missing=summary["missing"], longest=summary["longest_fallback"],
                by_deadline=bg["by_last_deadline"], planned=planned, cpu_ms_per_audio_s=data["cpu_ms_per_audio_s"],
                process_energy_mj_per_audio_s=data["process_energy_mj_per_audio_s"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("out",type=Path)
    p.add_argument("--verify",action="store_true",help="reuse saved runs without launching the benchmark")
    p.add_argument("--edge",action="store_true",help="short high-load boundary checks")
    p.add_argument("--limit",action="store_true",help="probe up to the executable's 384-stream ceiling")
    args=p.parse_args()
    schedule=[(n,30) for n in (192,224,256,224,192)] if args.edge else SCHEDULE
    if args.limit:
        schedule=[(n,20) for n in (288,320,352,384)]
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    inputs=None
    for index,(n,sec) in enumerate(schedule,1):
        name=f"capacity-{index}-{n}-{sec}"
        target=args.out/(name+".json.gz")
        if not args.verify:
            command=[args.binary,os.environ["HUSH_MODEL_BUNDLE"],os.environ["A"],os.environ["B"],
                     "--streams",str(n),"--seconds",str(sec),"--workers","4","--background-ms","20",
                     "--energy","--run-id",name]
            print(name,flush=True)
            raw=subprocess.check_output(command)
            target.write_bytes(gzip.compress(raw,mtime=0))
        raw=target.read_bytes()
        data=json.loads(gzip.decompress(raw))
        if inputs is None:
            inputs=data["input_sha256"]
        require(inputs==data["input_sha256"], "input clips changed")
        row=audit(data,name,n,sec)
        row.update(file=target.name,sha256=hashlib.sha256(raw).hexdigest())
        rows.append(row)
        print(json.dumps(row),flush=True)
    table=["| 序号 | 路数 | 秒 | 最低按时增强率 | 最慢一路 P99 ms | 回退帧 | 最长连续回退 | 缺失 | 后台按时完成 | 结果 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for i,r in enumerate(rows,1):
        table.append(f"| {i} | {r['sessions']} | {r['seconds']} | {r['min_enhanced_pct']:.5f}% | "
                     f"{r['max_stream_p99_ms']:.2f} | {r['fallback']} | {r['longest']} | {r['missing']} | "
                     f"{r['by_deadline']}/{r['planned']} | {'通过' if r['passed'] else '未通过'} |")
    (args.out/"summary.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    (args.out/"summary.md").write_text("\n".join(table)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
