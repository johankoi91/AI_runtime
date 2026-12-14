"""Read one or more complete logs produced by deadline.cpp."""
import sys
from pathlib import Path
from statistics import median

def read_log(path):
    events = {}
    for row in path.read_text().splitlines()[1:]:
        k, phase, start, method, misses, stable, error, *ready = row.split()
        key = (path.name, int(k), int(phase), int(start))
        assert method in ('full','slice','split','phase','size') and len(ready) == 20
        # Timestamps in the text file are truncated to whole microseconds.
        margins = [(i+1)*10000 - int(phase) - int(t) for i,t in enumerate(ready)]
        assert sum(m < 0 for m in margins) <= int(misses) <= sum(m <= 0 for m in margins)
        assert all(int(t) >= i*10000-int(phase) for i,t in enumerate(ready))
        assert method not in events.setdefault(key, {})
        events[key][method] = (int(misses),int(stable),float(error),int(ready[0])/1000)
    holdout = any('phase' in v for v in events.values())
    assert len(events)==50 and all(len(v)==(5 if holdout else 3) for v in events.values())
    phases = [1000*i + (750 if i%2 else 250) for i in range(10)] if holdout else range(500,10000,1000)
    assert {(k,p) for _,k,p,_ in events} == {(k,p) for k in (2,4,8,12,16) for p in phases}
    return events

data = {}
for f in sys.argv[1:]:
    rows = read_log(Path(f))
    assert not set(rows).intersection(data), 'duplicate file names'
    data.update(rows)
assert data, 'pass paths to the experiment logs'
methods = ['full','split','slice']
if 'phase' in next(iter(data.values())):
    methods += ['size', 'phase']
assert all(set(row)==set(methods) for row in data.values()), 'keep calibration and holdout logs separate'
for k in (2,4,8,12,16,None):
    group = [v for key,v in data.items() if k is None or key[1]==k]
    print('K',k,'events',len(group))
    for method in methods:
        m = [g[method] for g in group]
        print(method,'misses',sum(x[0] for x in m),'not_recovered',sum(x[1]<0 for x in m),
              'max_error',max(x[2] for x in m),'median_first_ms',round(median(x[3] for x in m),3))
    for base in [method for method in methods if method!='slice']:
        differences = [g[base][0] - g['slice'][0] for g in group]
        print('slice vs',base,'win/tie/loss',sum(x>0 for x in differences),differences.count(0),
              sum(x<0 for x in differences),'net_saved',sum(differences))
