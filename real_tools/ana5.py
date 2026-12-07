"""ana4.py <real dir> <label=npz:variant>...: grasp-initiation / holding statistics of a replay, per variant, split into
episodes used for mixR training and the two held-out ones (32, 33)."""
import sys, os, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
HOLD = ("00052", "00058")
EP = {}
for p in sorted(glob.glob(sys.argv[1] + "/ep_real_*.npz")):
    z = rl.load(p); m = rl.meta(z)
    if m["ok"]: EP[os.path.basename(p)[8:13]] = (z, m)
print(f"{'variant':34s} | starts closing when the IK does | keeps closed while carrying | opens within 1 s of the IK release | max joint err at descend (rad)")
for spec in sys.argv[2:]:
    lab, rest = spec.split("="); f, key = rest.rsplit(":", 1); P = np.load(f, allow_pickle=False)
    for grp, sel in (("all 10", lambda e: True), ("held-out 52/58", lambda e: e in HOLD), ("trained 8", lambda e: e not in HOLD)):
        init, hold, rel, je = [], [], [], []
        for ep, (z, m) in EP.items():
            if not sel(ep) or f"{ep}_{key}" not in P.files: continue
            names = m["phase_names"]; T = len(z["phase"]); sd = "R" if any("R:pick" in x for x in names.values()) else "L"; gi = 11 if sd == "R" else 5; a0 = gi - 5
            for n, t in enumerate(P[f"{ep}_idx"]):
                part = names[str(int(z["phase"][t]))].split("|")[1 if sd == "R" else 0]; ch = P[f"{ep}_{key}"][n]
                if z["state"][t, gi] > 0.2 and t + 29 < T and z["action"][t + 29, gi] < -0.3: init.append(ch[:, gi].min() < 0.0)
                if ("pick/lift" in part or "carry/" in part) and z["state"][t, gi] < -0.1: hold.append(ch[:10, gi].max() < 0.0)
                if z["state"][t, gi] < -0.1 and t + 29 < T and z["action"][t + 29, gi] > -0.05 and z["action"][t, gi] < -0.3: rel.append(ch[:, gi].max() > 0.0)
                if "pick/descend" in part and t + 9 < T:
                    ik = z["action"][t + 9, a0:a0 + 5] + np.array([0, 0, -0.111697, 0, 0.012822]); je.append(np.abs(ch[9, a0:a0 + 5] - ik).max())
        f_ = lambda a: f"{np.mean(a):.2f} ({int(np.sum(a))}/{len(a)})" if len(a) else "-"
        print(f"{lab + ' / ' + grp:34s} | {f_(init):30s} | {f_(hold):27s} | {f_(rel):33s} | {np.mean(je):.3f}")
