"""Reproduce the asynchronous comparison from independently validated traces."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys
from verify_async import verify_all, MODES


def report(folder):
    with gzip.open(folder / 'trials.json.gz', 'rt') as stream:
        rows = json.load(stream)
    verify_all(rows)
    with gzip.open(folder / 'rails.jsonl.gz', 'rt') as stream:
        samples = [json.loads(line) for line in stream]
    result = []
    for n in (1, 8, 32):
        for mode in MODES:
            group = [r for r in rows if r['streams']==n and r['policy']==mode]
            energy = []
            for r in group:
                start, end = r['start_unix'], r['end_unix']
                used = [p for p in samples if p['valid'] and p['start']>=start+.12 and p['end']<=end-.12]
                coverage = sum(p['end']-p['start'] for p in used)
                # The power recorder dates samples by arrival. Reject buffered
                # bursts with more than 25 ms overlap, preserving all PCM trials.
                if (coverage < (end-start)*.5 or len(used)<3 or
                        any(b['start'] < a['end']-.025 for a,b in zip(used,used[1:]))):
                    continue
                mw=sum(p['combined_mw']*(p['end']-p['start']) for p in used)/coverage
                energy.append(mw*(end-start)/(n*r['seconds']))
            row = dict(streams=n,policy=mode,power_windows=len(energy),
                       mj_per_audio_s=round(median(energy),3) if len(energy)==3 else None)
            for key in ('cpu_ms_per_audio_s','ready_p99_ms','max_stream_p99_ms','read_p99_ms'):
                row[key]=round(median(r[key] for r in group),3)
            for key in ('frames','enhanced','fallback','missing','gpu_steps','cpu_steps','gpu_batches','cpu_batches'):
                row[key]=sum(r[key] for r in group)
            result.append(row)
    return dict(trials=len(rows), peak_stream_p99_ms=max(r['max_stream_p99_ms'] for r in rows),
                max_abs_error=max(r['max_abs_error'] for r in rows), results=result)


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),allow_nan=False,indent=2))
