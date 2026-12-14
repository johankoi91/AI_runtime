"""Generate a small dispatch table from the first two paced trials on one device."""
import sys
from collections import defaultdict
from pathlib import Path

methods = ['slice', 'split', 'full']
counts = defaultdict(list)
for name in sys.argv[1:]:
    for line in Path(name).read_text().splitlines()[1:]:
        k, phase, offset, method, missed, *rest = line.split()
        counts[int(k), int(phase)//1000, method].append(int(missed))

print('// Calibrated using the original ten phase bins. Ties prefer slice, then split.')
print('static const char* select_plan(int k, int bin, bool use_phase) {')
for k in (2,4,8,12,16):
    for p in range(10):
        for m in methods:
            assert len(counts[k,p,m]) == 4, 'need both tracks and both runs'
    blind = min(methods,key=lambda m:sum(sum(counts[k,p,m]) for p in range(10)))
    choices = [min(methods,key=lambda m: sum(counts[k,p,m])) for p in range(10)]
    print('  if (k == %d) {' % k)
    print('    static const char* by_phase[] = {' + ', '.join('"'+m+'"' for m in choices) + '};')
    print('    return use_phase ? by_phase[bin] : "'+blind+'";')
    print('  }')
print('  throw std::invalid_argument("unknown backlog");')
print('}')
