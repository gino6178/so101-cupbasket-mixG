"""relfast.py <dir of converted real episodes (model convention)>: make the release decisive (12/7).

In the real IK demos the gripper command creeps from closed (-0.35) to 0.0 over ~0.9 s and only later goes to fully open
(median 2.65 s after the start). A policy that executes ~10 steps per chunk and re-plans from an unchanged observation
(the jaw reading does not move while it still clamps the vessel) restarts that ramp every time and never lets go - seen
on the real cell on 12/7. Here every release of a HELD vessel is rewritten: from its first step the command goes to
fully open within RAMP steps and stays open until the original command is open as well. Images and states are untouched.
Rewrites ep_real_*.npz in place (action, action_env)."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
RAMP = int(os.environ.get("RELFAST_RAMP", "6")); G_OPEN = 0.40
n_ep = n_rel = 0
for p in sorted(glob.glob(sys.argv[1] + "/ep_real_*.npz")):
    z = rl.load(p); a = np.array(z["action"], np.float32); s = np.asarray(z["state"], np.float32); k = 0
    for gi in (5, 11):
        g = a[:, gi].copy()
        if g.min() > -0.2:
            continue
        closed = g < g.min() + 0.03
        for t in np.where(closed[:-1] & ~closed[1:])[0] + 1:
            if s[t, gi] > 0.0:      # not holding anything
                continue
            nxt = np.where(g[t:] > 0.5 * G_OPEN)[0]
            end = t + (int(nxt[0]) if len(nxt) else len(g) - t)
            lv = float(g[t - 1])
            for j in range(t, end):
                a[j, gi] = lv + (G_OPEN - lv) * min(1.0, (j - t + 1) / RAMP)
            k += 1
    if k:
        out = dict(z); out["action"] = a
        if "action_env" in out:
            out["action_env"] = a[:, :12].copy()
        np.savez(p, **out); n_ep += 1; n_rel += k
    print(os.path.basename(p), "releases rewritten", k, flush=True)
print("RELFAST_DONE episodes", n_ep, "releases", n_rel)
