import re, sys, collections
from scipy.stats import fisher_exact
def load(f):
    E = []
    for l in open(f, encoding='utf-8', errors='replace'):
        m = re.search(r"ok=(\d) t=\s*([\d.]+)s arms=\{'L': \((\d+), (\d+)\), 'R': \((\d+), (\d+)\)\} fails=(.*)", l)
        if m:
            F = [dict(obj=int(x[0]), z=float(x[1]), tilt=float(x[2]), rd=float(x[3])) for x in re.findall(r"final\(obj=(\d+),u=[-+\d.]+,v=[-+\d.]+,z=([-+\d.]+),tilt=([\d.]+),rack_d=([\d.]+)", m[7])]
            E.append(dict(ok=int(m[1]), t=float(m[2]), L=(int(m[3]), int(m[4])), R=(int(m[5]), int(m[6])), F=F))
    return E
def cat(f):
    if f['tilt'] > 0.35 and f['z'] < 0.06: return 'tipped on the table'
    if f['z'] > 0.10: return 'still held in the air'
    if f['rd'] < 0.09: return 'at the basket, not counted'
    if f['z'] < 0.012 and f['tilt'] < 0.1: return 'untouched'
    return 'tilted / resting on something'
G = [('single-arm (only one arm has tasks)', lambda e: (e['L'][1] > 0) != (e['R'][1] > 0)), ('two-arm (both arms have tasks)', lambda e: e['L'][1] > 0 and e['R'][1] > 0), ('all', lambda e: True),
     ('  1 task', lambda e: e['L'][1] + e['R'][1] == 1), ('  one arm, 2 tasks', lambda e: e['L'][1] + e['R'][1] == 2 and ((e['L'][1] > 0) != (e['R'][1] > 0)))]
D = {n: load(f) for n, f in (a.split('=') for a in sys.argv[1:])}
names = list(D)
print(f"{'':38s}" + ''.join(f"{n:>26s}" for n in names))
for lab, f in G:
    row = f"{lab:38s}"; cells = []
    for n in names:
        S = [e for e in D[n] if f(e)]; ok = sum(e['ok'] for e in S); tt = [e['t'] for e in S if e['ok']]
        row += f"{ok:4d}/{len(S):3d} = {ok/max(len(S),1):.3f} t {sum(tt)/max(len(tt),1):4.1f}s"; cells.append((ok, len(S) - ok))
    if len(cells) == 2: row += f"   p={fisher_exact([list(cells[0]), list(cells[1])])[1]:.3g}"
    print(row)
for n in names:
    c = collections.Counter(cat(f) for e in D[n] for f in e['F']); print(n, 'failed objects:', sum(c.values()), dict(c.most_common()))
