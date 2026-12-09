import json, glob, re, collections, sys, numpy as np
D = sys.argv[1]
E = []
for g in range(4):
    for l in open(f'{D}/v4rec_rT_{g}/episodes.jsonl'):
        e = json.loads(l); e['seed'] = g; E.append(e)
two = lambda e: all(len(e['arms'][s]['tasks']) > 0 for s in 'LR')
def fin(e):
    out = {}
    for s in 'LR':
        for f in e['arms'][s]['fail']:
            m = re.search(r"final\(obj=(\d+),u=([-+\d.]+),v=([-+\d.]+),z=([-+\d.]+),tilt=([\d.]+),rack_d=([\d.]+),k=(\d+)/(\d+),stage=(\w+)\)", f)
            if m: out[int(m[1])] = dict(side=s, u=float(m[2]), v=float(m[3]), z=float(m[4]), tilt=float(m[5]), rd=float(m[6]))
    return out
def cat(f):
    if f['tilt'] > 0.35 and f['z'] < 0.06: return 'tipped on the table'
    if f['z'] > 0.10: return 'still held in the air'
    if f['rd'] < 0.09: return 'at the basket, not in / not released'
    if f['z'] < 0.012 and f['tilt'] < 0.1: return 'untouched / left standing'
    return 'tilted, resting on something'
T = [e for e in E if two(e)]; S1 = [e for e in E if not two(e)]
print('two-arm episodes', len(T), 'ok', sum(e['ok'] for e in T), '| single-arm', len(S1), 'ok', sum(e['ok'] for e in S1))
same = lambda e: len(set(j for _, j in e['pairs'])) < len(e['pairs'])
typ = lambda o: 'cup' if o < 3 else 'bowl'
for lab, f in (('same basket (stack / share)', same), ('different baskets', lambda e: not same(e))):
    X = [e for e in T if f(e)]; print(f'  {lab}: {sum(e["ok"] for e in X)}/{len(X)}')
c = collections.Counter(); 
for e in T: c[('+'.join(sorted(typ(o) for o, _ in e['pairs'])), bool(e['ok']))] += 1
print('  by object types:', {k: f"{c[(k, True)]}/{c[(k, True)] + c[(k, False)]}" for k in sorted(set(a for a, _ in c))})
F = [e for e in T if not e['ok']]
print('failed two-arm episodes:', len(F), '| timed out at 60 s:', sum(e['t'] >= 59.9 for e in F), '| arm-arm mesh contact in them:', sum(e['mesh'][0] > 0 for e in F), '(in successes:', sum(e['mesh'][0] > 0 for e in T if e['ok']), 'of', sum(e['ok'] for e in T), ')')
print('  min arm-arm clearance (m): failures median %.3f, successes median %.3f' % (np.median([e['minclr'] for e in F]), np.median([e['minclr'] for e in T if e['ok']])))
nf = collections.Counter(sum(not o for s in 'LR' for o in e['arms'][s]['ok']) for e in F); print('  tasks failed per failed episode:', dict(nf))
cc = collections.Counter(); side = collections.Counter(); ty = collections.Counter()
rows = []
for e in F:
    fs = fin(e)
    for o, f in fs.items():
        cc[cat(f)] += 1; side[f['side']] += 1; ty[typ(o)] += 1
    rows.append((e['seed'], e['ep'], e['pairs'], {s: e['arms'][s]['ok'] for s in 'LR'}, {o: (f['side'], cat(f), round(f['z'], 3), round(f['tilt'], 2), round(f['rd'], 3)) for o, f in fs.items()}, e['mesh'][0], round(e['minclr'], 3)))
print('  failed objects by final state:', dict(cc.most_common())); print('  by arm:', dict(side), 'by type:', dict(ty))
# is the failed object the one whose partner arm finished? order / which arm
for r in rows: print('   ', r)
