"""slip.py e [e..]: replay episode e (seed 11) via run._one-like path; for the holding arm log vessel offset in the
gripper frame, cmd speed, tracking -> where the vessel slips."""
import os, sys, json, math
import numpy as np
import mujoco
sys.path.insert(0, os.path.expanduser("~/v4w/repo/sim"))
from mj import run as RN, scene as S, coord as C
LOG = []
_ap = RN.ArmRunner._apply
def _apply(self, t):
    nm = _ap(self, t)
    if LOG and t <= max(r[0] for r in LOG[-4:] if r[1] == self.s) if any(r[1] == self.s for r in LOG[-4:]) else False:
        return nm
    if self.stage in ("pick", "carry", "place") and self.k < len(self.tasks):
        ep = self.ep
        i, _ = self.tasks[self.k]
        c, q = ep.vessel(i)
        x = ep.arm_x(self.s)
        tip, R = self.kin.fk(x)
        off = R.T @ (np.asarray(c) - tip)
        Rv = np.zeros(9); mujoco.mju_quat2Mat(Rv, q)
        tilt = math.degrees(math.acos(np.clip(Rv[8], -1, 1)))
        e = float(np.abs(x[:5] - self.q_cmd).max())
        m, d = ep.m, ep.d
        bid = m.geom_bodyid
        vb = set(np.flatnonzero([m.body_rootid[b] == m.body_rootid[ep.ids.obj[i]] if hasattr(ep.ids, 'obj') else False for b in range(m.nbody)]))
        cons = []
        for k in range(d.ncon):
            g1, g2 = d.contact[k].geom1, d.contact[k].geom2
            b1, b2 = bid[g1], bid[g2]
            if b1 in vb or b2 in vb:
                o = b2 if b1 in vb else b1
                cons.append(m.body(o).name)
        LOG.append((t, self.s, self.stage, nm, off, tilt, e, self.q_cmd.copy(), float(ep.d.qpos[ep.ids.grip_q[self.s]]), sorted(set(cons))))
    return nm
RN.ArmRunner._apply = _apply
for e in map(int, sys.argv[1:]):
    LOG.clear()
    r = RN._one((e, int(os.environ.get("SEED", 11)), False, True, False, "/tmp", None))
    print("EP", e, r["ok"], [f[:90] for a in r["arms"].values() for f in a.get("fail", [])])
    for s in ("L", "R"):
        L = [x for x in LOG if x[1] == s]
        if not L: continue
        ref = None; prev = None
        for j, (t, _, st, nm, off, tilt, er, qc, g, cons) in enumerate(L):
            if nm == "lift" and ref is None and j + 1 < len(L) and L[j + 1][3] != "lift":
                ref = off
            if ref is None and st == "carry":
                ref = off
            if ref is None:
                if os.environ.get('ALL') and j % 3 == 0: print(f"  pre {s} {t:6.2f} {st:6s} {nm:8s} tilt={tilt:5.1f} trk={er:.3f} grip={g:+.3f} off={np.round(off*1000).astype(int)} {cons}")
                continue
            v = 0.0 if prev is None else float(np.abs(qc - prev[0]).max() / max(t - prev[1], 1e-3))
            prev = (qc, t)
            d = np.linalg.norm(off - ref) * 1000
            if j % 6 == 0 or d > 8:
                print(f"  {s} {t:6.2f} {st:6s} {nm:8s} slip={d:5.1f}mm tilt={tilt:5.1f} trk={er:.3f} vcmd={v:.2f} grip={g:+.3f} {cons}")
            if d > 40: break
