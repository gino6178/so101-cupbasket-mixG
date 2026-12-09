import json, collections, sys
typ = lambda o: 'cup' if o < 3 else 'bowl'
def load(d, tag):
    E = []
    for g in range(4):
        for l in open(f'{d}/v4rec_{tag}_{g}/episodes.jsonl'): E.append(json.loads(l))
    return E
def cls(e):
    nL, nR = len(e['arms']['L']['tasks']), len(e['arms']['R']['tasks'])
    onearm2 = (nL + nR == 2) and (nL == 0 or nR == 0)
    by = collections.defaultdict(list)
    for o, j in e['pairs']: by[j].append(typ(o))
    cc = any(v.count('cup') >= 2 for v in by.values()); bb = any(v.count('bowl') >= 2 for v in by.values()); cb = any('cup' in v and 'bowl' in v for v in by.values())
    return onearm2, cc, bb, cb, nL > 0 and nR > 0
rows = [('all 240', lambda c: True), ('without one-arm-2-task scenes', lambda c: not c[0]), ('  single arm, one task', lambda c: not c[0] and not c[4]), ('  two arms', lambda c: c[4]),
        ('  two arms: cup + cup into one basket', lambda c: c[4] and c[1]), ('  two arms: bowl + bowl into one basket', lambda c: c[4] and c[2]), ('  two arms: cup + bowl into one basket', lambda c: c[4] and c[3]),
        ('  two arms: different baskets', lambda c: c[4] and not (c[1] or c[2] or c[3])), ('one arm, two tasks (excluded)', lambda c: c[0])]
tags = sys.argv[2:]; D = {t: [(cls(e), bool(e['ok']), e) for e in load(sys.argv[1], t)] for t in tags}
print(f"{'':42s}" + ''.join(f"{t:>20s}" for t in tags))
for lab, f in rows:
    print(f"{lab:42s}" + ''.join(f"{sum(ok for c, ok, _ in D[t] if f(c)):9d}/{sum(1 for c, ok, _ in D[t] if f(c)):3d} = {sum(ok for c, ok, _ in D[t] if f(c)) / max(sum(1 for c, ok, _ in D[t] if f(c)), 1):.2f}" for t in tags))
# cup + cup failures: where did the cups end up
import re
for t in tags:
    out = []
    for c, ok, e in D[t]:
        if c[4] and c[1] and not ok:
            for s in 'LR':
                for f in e['arms'][s]['fail']:
                    m = re.search(r"final\(obj=(\d+),u=([-+\d.]+),v=([-+\d.]+),z=([-+\d.]+),tilt=([\d.]+),rack_d=([\d.]+)", f)
                    if m: out.append((s, int(m[1]), float(m[4]), float(m[5]), float(m[6])))
    print(t, 'cup+cup failures (arm, obj, final z m, tilt rad, distance to basket m):', out)
