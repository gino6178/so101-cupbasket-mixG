"""lagfit.py: fit a delay + first-order lag (s[t+1] = s[t] + a*(u[t-d] - s[t])) per joint on the real IK demos."""
import sys, glob, json, numpy as np
sys.path.insert(0, 'tools'); import rl
np.set_printoptions(precision=3, suppress=True, linewidth=200)
E = []
for p in sorted(glob.glob('xnew_local/ep_real_*.npz')):
    z = rl.load(p); m = rl.meta(z)
    s = np.concatenate([np.asarray(z['state'], float), np.asarray(z['state_slide'], float)], 1); a = np.concatenate([np.asarray(z['action'], float), np.asarray(z['slide'], float)], 1)
    E.append((s, a))
print('episodes', len(E), 'frames', sum(len(s) for s, _ in E), 'fps', m.get('fps', '?'), 'meta keys', sorted(m.keys())[:14])
NM = ['pan', 'lift', 'elbow', 'wflex', 'wroll', 'grip']
def sim(u, s0, alpha, d):
    out = np.empty(len(u)); x = s0
    for t in range(len(u)):
        out[t] = x; x = x + alpha * (u[max(t - d, 0)] - x)
    return out
res = {}
for j in range(14):
    best = None
    for d in range(0, 7):
        for alpha in np.arange(0.08, 1.001, 0.04):
            err = []; 
            for s, a in E:
                if np.ptp(a[:, j]) < 0.05: continue
                off = np.median(s[:, j] - a[:, j])  # static offset (droop / calibration)
                err.append(sim(a[:, j], s[0, j] - off, alpha, d) + off - s[:, j])
            if not err: continue
            r = float(np.sqrt(np.mean(np.concatenate(err) ** 2)))
            if best is None or r < best[0]: best = (r, d, float(alpha))
    if best is None: continue
    naive = float(np.sqrt(np.mean(np.concatenate([(a[:, j] + np.median(s[:, j] - a[:, j]) - s[:, j]) for s, a in E if np.ptp(a[:, j]) >= 0.05]) ** 2)))
    side = 'L' if j < 6 else ('R' if j < 12 else 'S'); nm = (NM[j % 6] if j < 12 else 'slide' + 'LR'[j - 12])
    tau = -1 / (30 * np.log(1 - min(best[2], 0.999))) if best[2] < 1 else 0
    print(f'{side} {nm:7s} delay {best[1]} steps, alpha {best[2]:.2f} (tau {tau*1000:4.0f} ms) rmse {best[0]:.4f} (no model {naive:.4f})')
    res[j] = dict(d=best[1], alpha=best[2])
json.dump(res, open('lagfit.json', 'w'))
