"""Fin-Ray (visual) blade penetration into the held vessel, stock-jaw physics: python -m sim.mj.penetration [episodes]
Prints per blade (fixed / moving, moving also with the display gripper offset MJ_GRIP_VIS) and vessel type the
median / p90 / max penetration (mm) over the grasp + carry frames."""

import collections
import os
import sys

import mujoco
import numpy as np

from . import run as R
from . import scene as S

GRIP_VIS = float(os.environ.get("MJ_GRIP_VIS", 0.14))


def main():
    n_ep = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    _, m = S.build()
    ids = S.Ids(m)
    dd = mujoco.MjData(m)
    bl = {s: {k: [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0
                  and m.body(m.geom_bodyid[g]).name == f"{s}_{b}" and "blade" in m.mesh(m.geom_dataid[g]).name]
              for k, b in (("fixed", "gripper"), ("moving", "moving_jaw_so101_v1"))} for s in S.SIDES}
    pen = collections.defaultdict(list)
    for e in range(n_ep):
        rng = np.random.default_rng([91, e])
        ep = None
        for _ in range(20):
            try:
                ep = R.Episode(m, ids, rng)
                break
            except RuntimeError:
                pass
        orig = R.ArmRunner.step

        def st(self, t, ep=ep):
            orig(self, t)
            if self.stage not in ("pick", "carry", "place") or self.plan is None or self.k >= len(self.tasks):
                return
            if self.plan.at(t - self.t0)[0] not in ("close", "settle", "lift", "raise", "carry", "align", "lower"):
                return
            i, _ = self.tasks[self.k]
            vg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ids.obj[i]]
            dd.qpos[:] = ep.d.qpos
            dd.qpos[ids.grip_q[self.s]] = ep.d.qpos[ids.grip_q[self.s]] + GRIP_VIS
            mujoco.mj_forward(m, dd)
            for k in ("fixed", "moving"):
                dmin = min(mujoco.mj_geomDistance(m, dd, bg, g2, 0.05, None) for bg in bl[self.s][k] for g2 in vg)
                pen[(k, S.OBJ_TYPE[i])].append(max(0.0, -dmin))

        R.ArmRunner.step = st
        ep.run()
        R.ArmRunner.step = orig
    for (k, t), v in sorted(pen.items()):
        v = np.array(v) * 1000
        print(f"{k:6s} {('cup', 'bowl')[t]:4s} n={len(v):5d} penetration mm median {np.median(v):4.1f} p90 "
              f"{np.percentile(v, 90):4.1f} max {v.max():4.1f}")


if __name__ == "__main__":
    main()
