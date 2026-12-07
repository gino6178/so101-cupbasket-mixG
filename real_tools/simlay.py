"""simlay.py <chain dir> <sim episode dir> [n]: grasp / release tip positions (env frame, FK of the recorded joints) per
commanded basket index in a sim recording -> where the basket row and the vessel starts really are."""
import sys, os, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
from scipy.spatial.transform import Rotation as Rot
np.set_printoptions(precision=3, suppress=True, linewidth=200)
C = json.load(open(sys.argv[1] + "/chain.json")); TIP = np.array(C["FIX_TIP"]); DY = C["DY"]
def tr(pos, q):
    T = np.eye(4); T[:3, :3] = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix(); T[:3, 3] = pos; return T
def fk(chain, q):
    T = np.eye(4)
    for b in chain:
        T = T @ tr(b["pos"], b["quat"])
        for j in b["joints"]:
            a, v = np.array(j["axis"]), q[j["name"]]; J = np.eye(4)
            if j["type"] == 2: J[:3, 3] = a * v
            else:
                J[:3, :3] = Rot.from_rotvec(a * v).as_matrix(); p = np.array(j["pos"]); J[:3, 3] = p - J[:3, :3] @ p
            T = T @ J
    return T
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
def tip(sd, s, sl):
    a0, k = {"L": (0, 0), "R": (6, 1)}[sd]; q = {f"{sd}_{n}": s[a0 + i] for i, n in enumerate(ARM)}; q["slide"] = sl[k]
    T = fk(C["chain"][sd], q); return T[:3, 3] + T[:3, :3] @ TIP + [0, DY, 0]
G, Rl = [], {0: [], 1: [], 2: []}
fs = sorted(glob.glob(sys.argv[2] + "/ep_*.npz"))[:int(sys.argv[3]) if len(sys.argv) > 3 else 40]
for f in fs:
    z = rl.load(f); m = rl.meta(z); st, sl = np.asarray(z["state"]), np.asarray(z["state_slide"])
    if len(m["pairs"]) != 1: continue
    for sd, gi in (("L", 5), ("R", 11)):
        g = st[:, gi]; c = np.where((g[1:] < 0.0) & (g[:-1] >= 0.0))[0]; o = np.where((g[1:] > 0.2) & (g[:-1] <= 0.2))[0]
        if len(c) and len(o) and o[-1] > c[0]:
            G.append(tip(sd, st[c[0] + 1], sl[c[0] + 1])); Rl[m["pairs"][0]["basket"]].append(tip(sd, st[o[-1] + 1], sl[o[-1] + 1]))
G = np.array(G); print("meta joint_convention:", m.get("joint_convention"), "| episodes used", len(G), "of", len(fs))
print("grasp  x %.3f..%.3f  y pct[0,25,50,75,100] %s" % (G[:, 0].min(), G[:, 0].max(), np.percentile(G[:, 1], [0, 25, 50, 75, 100]).round(3)))
for j in range(3):
    if Rl[j]: a = np.array(Rl[j]); print(f"release into basket {j}: n={len(a)} x mean {a[:, 0].mean():.3f} y mean {a[:, 1].mean():+.3f} (min {a[:, 1].min():+.3f} max {a[:, 1].max():+.3f})")
