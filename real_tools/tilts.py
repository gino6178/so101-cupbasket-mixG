"""tilts.py <dir or npz>... [--sim]: jaw-axis tilt from vertical and camera-side rise (deg) of the gripper at every
grasp (gripper closes) and release (gripper opens), from the recorded joints. --sim: states are in the MuJoCo convention."""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl, wmodel as M
np.set_printoptions(precision=1, suppress=True, linewidth=200)
sim = "--sim" in sys.argv; args = [a for a in sys.argv[1:] if a != "--sim"]; tipdir = M.TIP / np.linalg.norm(M.TIP)
fs = []
for a in args: fs += sorted(glob.glob(a + "/ep_*.npz")) if os.path.isdir(a) else [a]
R = {"grasp": [], "release": []}
for f in fs[:int(os.environ.get("NMAX", 200))]:
    z = rl.load(f); m = rl.meta(z)
    if not m.get("ok"): continue
    st = np.concatenate([np.asarray(z["state"]), np.asarray(z["state_slide"])], 1); cth, oth = (0.0, 0.2) if sim else (0.1, 0.1)
    for side, gi, a0, k in (("L", 5, 0, 12), ("R", 11, 6, 13)):
        g = st[:, gi]; ev = [("grasp", i) for i in np.where((g[1:] < cth) & (g[:-1] >= cth))[0]] + [("release", i) for i in np.where((g[1:] > oth) & (g[:-1] <= oth))[0] if i > 30]
        for kind, i in ev:
            T = M.fk(side, st[i, a0:a0 + 5].astype(float) + (0 if sim else M.DQ), st[i, k]); d = T[:3, :3] @ tipdir
            R[kind].append((np.degrees(np.arccos(np.clip(-d[2], -1, 1))), np.degrees(np.arcsin(np.clip(T[2, 1], -1, 1))), (T[:3, 3] + T[:3, :3] @ M.TIP)[2] * 1000))
for kind, v in R.items():
    if not v: continue
    v = np.array(v); q = lambda a: np.percentile(a, [5, 25, 50, 75, 95]).round(0)
    print(f"{kind:7s} n={len(v):4d} | jaw-axis tilt pct[5,25,50,75,95] {q(v[:, 0])} | camera-side rise {q(v[:, 1])} | tip z mm {q(v[:, 2])}")
