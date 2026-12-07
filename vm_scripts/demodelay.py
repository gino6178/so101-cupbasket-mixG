"""demodelay.py <glob> [max]: per demo, which arms move (action change), start delay of each arm and longest mid-episode idle (s, 10 Hz assumed via meta fps)."""
import glob, json, sys, numpy as np
fs = sorted(glob.glob(sys.argv[1]))[: int(sys.argv[2]) if len(sys.argv) > 2 else 400]
R = []
for f in fs:
    z = np.load(f, allow_pickle=True); a = z["action"]; m = json.loads(str(z["meta"]))
    hz = m.get("fps", m.get("hz", 10))
    mv = []
    for s in (slice(0, 6), slice(6, 12)):
        d = np.abs(np.diff(a[:, s], axis=0)).max(1) > 2e-3
        if not d.any(): mv.append(None); continue
        idx = np.where(d)[0]; gaps = np.diff(idx)
        mv.append((idx[0] / hz, (gaps.max() - 1) / hz if len(gaps) else 0, (idx[-1] - idx[0]) / hz))
    R.append((len(a) / hz, mv, m))
two = [r for r in R if all(x is not None for x in r[1])]
print("files", len(R), "both arms move", len(two), "keys", list(R[0][2].keys())[:20])
if two:
    late = np.array([max(x[0] for x in r[1]) for r in two]); idle = np.array([max(x[1] for x in r[1]) for r in two]); T = np.array([r[0] for r in two])
    print(f"two-arm: len {T.mean():.1f}s | later-arm start delay mean {late.mean():.1f} med {np.median(late):.1f} p90 {np.percentile(late,90):.1f} | longest idle mean {idle.mean():.1f} p90 {np.percentile(idle,90):.1f}")
    print("frac later arm starts after 10 s:", (late > 10).mean().round(2), " after 20 s:", (late > 20).mean().round(2))
