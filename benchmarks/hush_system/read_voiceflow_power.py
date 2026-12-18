"""Align complete device-level powermetrics samples to a controlled VoiceFlow run."""
import json
import os
import plistlib
import sys
import time
from datetime import timezone
from pathlib import Path

def capture():
    raw=b""
    while True:
        chunk=os.read(0,65536)
        if not chunk and not raw.strip():break
        if not chunk:chunk=b"\x00"
        raw+=chunk
        while b"\x00" in raw:
            part,raw=raw.split(b"\x00",1)
            if not part.strip():continue
            end=time.time()
            d=plistlib.loads(part)
            dt=d["elapsed_ns"]/1e9
            p=d["processor"]
            stamp=d["timestamp"].replace(tzinfo=timezone.utc).timestamp()
            # Plist datetimes have whole-second precision. Reject buffered or
            # shifted samples rather than pretending that the interval is exact.
            valid=-.05<=end-stamp<1.2 and .05<dt<1.2
            print(json.dumps(dict(start=end-dt,end=end,valid=valid,source_s=stamp,
                    cpu_mw=p["cpu_power"],gpu_mw=p["gpu_power"],ane_mw=p["ane_power"],
                    combined_mw=p["combined_power"],thermal=d["thermal_pressure"])),flush=True)
    if raw.strip():raise ValueError("incomplete plist at EOF")

def summarize(name):
    d=json.loads(Path(name+'.json').read_text())
    samples=[json.loads(line) for line in Path(name+'.jsonl').read_text().splitlines()]
    rows=[]
    for x in d["runs"]:
        kept=[z for z in samples if z['valid'] and z['start']>=x['start_unix']+.12 and z['end']<=x['end_unix']-.12]
        if len(kept)<3:raise ValueError((name,x['policy'],len(kept),'insufficient aligned intervals'))
        total=sum(z['end']-z['start'] for z in kept)
        row=dict(policy=x['policy'],round=x['round'],samples=len(kept),seconds=total,
                 thermal=sorted(set(z['thermal'] for z in kept)))
        for key in ('cpu_mw','gpu_mw','ane_mw','combined_mw'):
            row[key]=sum(z[key]*(z['end']-z['start']) for z in kept)/total
        rows.append(row)
    return dict(source='macOS powermetrics; device-wide CPU + GPU + ANE, excludes other rails',
                sampling='arrival timestamp, whole intervals only, 120 ms guard on each end',rows=rows)
if __name__=='__main__':
    if sys.argv[1]=='--capture':capture()
    else:print(json.dumps(summarize(sys.argv[1]),indent=2))
