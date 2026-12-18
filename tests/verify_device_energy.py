"""Check time-aligned component power and equal input work. Uses no Apple SDK."""
import json
import math
import gzip
from pathlib import Path
from statistics import median

def check(ok, why):
    if not ok:
        raise ValueError(why)

def verify(report, rails, samples):
    rows = rails['rows']
    check(len(rows) == len(report['runs']) > 1, 'missing power windows')
    groups = {}
    for r, p in zip(report['runs'],rows):
        key = r['policy']
        check((key,r['round']) == (p['policy'],p['round']), 'power window identity')
        t0,t1 = r['start_unix'],r['end_unix']
        check(t1>t0 and abs((t1-t0)-r['duration_s']) < .01, 'clock drift')
        valid = [s for s in samples if s['valid'] and s['start']>=t0+.12 and s['end']<=t1-.12]
        check(len(valid)==p['samples'] >= 3, 'power sample coverage')
        seconds=sum(s['end']-s['start'] for s in valid)
        check(abs(seconds-p['seconds']) < .00001, 'power interval mismatch')
        for name in ('cpu_mw','gpu_mw','ane_mw','combined_mw'):
            actual=sum(s[name]*(s['end']-s['start']) for s in valid)/seconds
            check(math.isfinite(actual) and actual>=0 and abs(actual-p[name])<.00001,'power mismatch')
        if 'frames' in r:
            check(r['frames']==r['timely']+r['missed'] and r['unfinished_after_drain']==0,'work accounting')
            check(r['frames']==sum(s['frames'] for s in r['streams']),'dropped stream')
            check(r['accuracy_pass']==(r['max_abs_error']<=5e-5),'accuracy gate')
        groups.setdefault(key,[]).append(p['combined_mw'])
    return {k:median(v) for k,v in groups.items()}

def audit(folder, name):
    def content(key):
        path=folder/key
        return path.read_bytes() if path.exists() else gzip.decompress(Path(str(path)+'.gz').read_bytes())
    return verify(json.loads(content(name+'.json')), json.loads(content(name+'-power.json')),
                  [json.loads(x) for x in content(name+'.jsonl').splitlines() if x.strip()])

if __name__=='__main__':
    import sys
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2])))
