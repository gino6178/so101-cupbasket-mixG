import json, sys, collections, numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
R = collections.defaultdict(list)
for l in open(sys.argv[1]):
    r = json.loads(l); R[r['ep']].append(r)
for ep, T in sorted(R.items()):
    t = np.array([r['t'] for r in T]); n = len(T)
    tip = {s: np.array([r[s]['tip'] for r in T]) for s in 'LR'}; g = {s: np.array([r[s]['g'] for r in T]) for s in 'LR'}; gc = {s: np.array([r[s]['gc'] for r in T]) for s in 'LR'}
    objs = [o[0] for o in T[0]['o']]; O = {o[0]: np.array([[x for x in rr['o'][k][2:6]] for rr in T]) for k, o in enumerate(T[0]['o'])}; bk = {o[0]: o[1] for o in T[0]['o']}
    sp = {s: np.r_[0, np.linalg.norm(np.diff(tip[s], axis=0), axis=1)] * 30 for s in 'LR'}   # tip speed m/s
    mov = {s: sp[s] > 0.01 for s in 'LR'}
    both = (mov['L'] & mov['R']).mean() * t[-1]; onlyL = (mov['L'] & ~mov['R']).mean() * t[-1]; onlyR = (~mov['L'] & mov['R']).mean() * t[-1]; none = (~mov['L'] & ~mov['R']).mean() * t[-1]
    print(f"== ep {ep}: {t[-1]:.1f} s logged | both arms moving {both:.1f} s, only L {onlyL:.1f} s, only R {onlyR:.1f} s, neither {none:.1f} s")
    for s in 'LR':
        cl = np.where((gc[s][1:] < 0) & (gc[s][:-1] >= 0))[0]; op = np.where((gc[s][1:] > 0.2) & (gc[s][:-1] <= 0.2))[0]
        print(f"   {s}: closes at {np.round(t[cl], 1).tolist()} opens at {np.round(t[op], 1).tolist()}; first moves at {t[np.argmax(mov[s])]:.1f} s; still for the last {t[-1] - t[n - 1 - np.argmax(mov[s][::-1])]:.1f} s")
    for o in objs:
        z, tilt = O[o][:, 2], O[o][:, 3]
        up = np.where(z > 0.04)[0]; tp = np.where(tilt > 0.35)[0]
        d = {s: np.linalg.norm(tip[s] - np.c_[O[o][:, 0], O[o][:, 1], O[o][:, 2]], axis=1) for s in 'LR'}
        msg = f"   obj {o} ({'cup' if o < 3 else 'bowl'}) -> basket {bk[o]}: lifted at {t[up[0]]:.1f} s" if len(up) else f"   obj {o} -> basket {bk[o]}: never lifted"
        if len(tp):
            k = tp[0]; msg += f"; tilt > 0.35 first at {t[k]:.1f} s (z {z[k]:.3f}; tip distance L {d['L'][k]:.3f} R {d['R'][k]:.3f} m)"
        msg += f"; final z {z[-1]:.3f} tilt {tilt[-1]:.2f}"
        print(msg)
