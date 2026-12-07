"""nvcomp 11/27: AEGIS / VLSA plug-and-play CBF safety layer (arXiv 2512.11891, github THU-RCSCT/vlsa-aegis) on the
bimanual pi0.5 policy (oracle PolicyDriver, V4_AEGIS=1). GLUE ONLY - the barrier, its analytic gradients and the
separating-direction dynamics are upstream's (aegis_cbf.py = verbatim main/utils.py), the QP is upstream's form
(cvxpy + OSQP, weighted least squares to the policy command, one linear CBF row per obstacle pair, z_ij re-integrated
with dz = (I - z z^T) u_z dt after every solve).

What changes vs upstream (single arm, EE ellipsoid vs one VLM-detected obstacle ellipsoid, Cartesian twist input):
  * obstacles = the OTHER arm: every chain capsule of sim/mj/coord.py (_geom: link meshes as capsules, Fin-Ray blade
    segments) of L vs R, from the measured joints/slides only (deployable). Optional V4_AEGIS_HELD=1 adds the vessel
    hanging in each gripper - PRIVILEGED (sim vessel pose via coord._held_any), off by default.
  * each capsule -> the ellipsoid containing it (semi-axes b = 1.25 r, a = max(hl / 0.6, hl + r), + D/2 margin).
  * control input = the 12 joint/slide velocities of both arms u = (cmd - measured) / CTRL_DT; upstream's body-twist
    coefficients (a_v, a_omega) are mapped through MuJoCo Jacobians for arm L (ellipsoid i), and for arm R (ellipsoid
    j, upstream treats it as static) through rigid-motion invariance of h_ij (checked against finite differences).
  * V4_AEGIS_MODE=brake (PACS idea, arXiv 2511.06385, approximated): same rows, but the decision variables are one
    speed scale per arm lam in [0, 1] along the policy's own command (u = lam * u_ref): brake on the path, no deflection.
"""
from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

sys.path.append(os.environ.get("V4_AEGIS_PYLIB", "/home/USER/v4w/aegis_pylib"))  # cvxpy/osqp (appended: env numpy wins)
import cvxpy as cp  # noqa: E402

from sim.mj import coord as C  # noqa: E402
from sim.mj import scene as S  # noqa: E402

from .aegis_cbf import compute_h_coeffs_3d, project_matrix, vector_hat  # noqa: E402  (upstream, verbatim)

MODE = os.environ.get("V4_AEGIS_MODE", "qp")  # qp (AEGIS deflection) | brake (PACS-style speed scaling on the path)
ALPHA = float(os.environ.get("V4_AEGIS_ALPHA", 10.0))  # upstream: "... + 10 * h >= 0"
D = float(os.environ.get("V4_AEGIS_D", 0.02))  # m clearance margin (split over both ellipsoids)
ACT = float(os.environ.get("V4_AEGIS_ACT", 0.10))  # m: capsule pairs closer than this get a CBF row
NPAIR = int(os.environ.get("V4_AEGIS_NPAIR", 6))
HELD = os.environ.get("V4_AEGIS_HELD", "0") == "1"  # PRIVILEGED held-vessel capsules (sim object pose)
DT = 1.0 / 30.0  # run.CTRL_DT
K_E = 1.25
ZW = 30  # warm-start iterations of upstream's z dynamics for a newly active pair
SIDE = (("L", 0, 12), ("R", 6, 13))  # action row layout: q 5 + jaw at o, slide at si


class Aegis:
    def __init__(self, script):
        self.sc = script
        self.kin = script.kin
        self.d, self.dof = {}, {}
        for s in ("L", "R"):
            k = self.kin[s]
            m = k.m
            self.d[s] = mujoco.MjData(m)
            self.d[s].qpos[:] = m.qpos0
            jq = list(k.qa) + [k.qs]
            self.dof[s] = [int(m.jnt_dofadr[int(np.nonzero(m.jnt_qposadr == a)[0][0])]) for a in jq]
            C._geom(k, s)
        self.n_act = self.n_fail = 0
        print(f"V4_AEGIS mode={MODE} alpha={ALPHA} D={D} act={ACT} npair={NPAIR} held(privileged)={HELD}", flush=True)

    # ------------------------------------------------------------------ geometry (glue)
    def _ells(self, s, x, grip, arm):
        """Ellipsoids (center, R, semi-axes, Jp 3x6, Jr 3x6) + capsules (A, B, r) of arm s at x (5 joints + slide)."""
        k, d = self.kin[s], self.d[s]
        m = k.m
        caps, segs = C._geom(k, s)
        d.qpos[k.qa] = x[:5]
        d.qpos[k.qs] = x[5]
        if hasattr(k.ids, "grip_q"):
            d.qpos[k.ids.grip_q[s]] = grip
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        items = []  # (A, B, r, body)
        for g, ax, hl, r in caps:
            c = d.geom_xpos[g]
            a = d.geom_xmat[g].reshape(3, 3)[:, ax] * hl
            items.append((c - a, c + a, r, int(m.geom_bodyid[g])))
        for g0, g1, r in segs:
            items.append((d.geom_xpos[g0].copy(), d.geom_xpos[g1].copy(), r, int(m.geom_bodyid[g0])))
        if HELD and arm is not None:
            hv = C._held_any(arm)  # PRIVILEGED: vessel pose from the sim
            if hv is not None:
                gb = m.body(f"{s}_gripper").id
                tip, Rg = k.fk(np.asarray(x, float))
                items.append((tip + Rg @ hv[0], tip + Rg @ hv[1], hv[2], gb))
        out = []
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for A, B, r, b in items:
            c = 0.5 * (A + B)
            e = B - A
            hl = 0.5 * float(np.linalg.norm(e))
            u = e / (2 * hl) if hl > 1e-9 else np.array([1.0, 0.0, 0.0])
            t = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
            t /= np.linalg.norm(t)
            Re = np.stack([u, t, np.cross(u, t)], 1)
            sa = max(hl / np.sqrt(1 - 1 / K_E ** 2), hl + r) + 0.5 * D
            sb = K_E * r + 0.5 * D
            mujoco.mj_jac(m, d, jp, jr, c, b)
            out.append((c, Re, np.array([sa, sb, sb]), jp[:, self.dof[s]].copy(), jr[:, self.dof[s]].copy(), A, B, r))
        return out

    # ------------------------------------------------------------------ filter one action row
    def filter(self, r, a):
        """a: (14,) policy action row of env r -> (14,) filtered row (jaws untouched); errors -> unfiltered row."""
        try:
            return self._filter(r, a)
        except Exception as e:  # noqa: BLE001
            self.n_err = getattr(self, "n_err", 0) + 1
            if self.n_err <= 3:
                import traceback  # noqa: PLC0415
                print(f"V4_AEGIS error {e!r}\n{traceback.format_exc()}", flush=True)
            return a

    def _filter(self, r, a):
        ep, Sn = self.sc.eps[r], self.sc.snap
        x = {s: np.asarray(Sn["x"][s][r], float) for s in ("L", "R")}
        E = {s: self._ells(s, x[s], float(Sn["grip"][s][r]), ep.arms[s]) for s in ("L", "R")}
        L, Rr = E["L"], E["R"]
        A1 = np.array([e[5] for e in L])[:, None]
        B1 = np.array([e[6] for e in L])[:, None]
        A2 = np.array([e[5] for e in Rr])[None]
        B2 = np.array([e[6] for e in Rr])[None]
        r1 = np.array([e[7] for e in L])[:, None]
        r2 = np.array([e[7] for e in Rr])[None]
        cl = C._segdist(A1, B1, A2, B2) - r1 - r2  # capsule clearance (N, M)
        zs = getattr(ep, "_aeg_z", None)
        if zs is None:
            zs = ep._aeg_z = {}
        idx = np.argsort(cl, axis=None)[:NPAIR]
        pairs = [np.unravel_index(i, cl.shape) for i in idx if cl.flat[i] < ACT]
        for key in list(zs):
            if key not in pairs:
                del zs[key]
        if not pairs:
            return a
        u_ref = np.r_[(np.r_[a[0:5], a[12]] - x["L"]), (np.r_[a[6:11], a[13]] - x["R"])] / DT
        rows = []  # (g (12,), a_uz (3,), h, mu_row, key)
        for key in pairs:
            ei, ej = L[key[0]], Rr[key[1]]
            pi, Ri, Qi, JpL, JrL = ei[:5]
            pj, Rj, Qj, JpR, JrR = ej[:5]
            z = zs.get(key)
            if z is None:  # upstream init: z_fixed = (p2 - p1) / |p2 - p1|, then upstream's z dynamics to convergence
                z = (pj - pi) / (np.linalg.norm(pj - pi) + 1e-12)
                for _ in range(ZW):
                    mu = compute_h_coeffs_3d(pi, Qi, Ri, pj, Qj, Rj, z)[4]
                    z = z + (np.eye(3) - np.outer(z, z)) @ (10 * mu) * DT
                    z = z / np.linalg.norm(z)
            a_v, a_om, a_uz, h, mu = compute_h_coeffs_3d(pi, Qi, Ri, pj, Qj, Rj, z)
            gv, gw = a_v @ Ri.T, a_om @ Ri.T  # world-frame dh/dp_i, dh/domega_i (upstream coefficients are body-frame)
            gL = gv @ JpL + gw @ JrL
            gR = -gv @ JpR + (gv @ vector_hat(pi - pj)) @ JrR - gw @ JrR + (mu @ vector_hat(z)) @ JrR
            rows.append((np.r_[gL, gR], a_uz, float(h), mu, key, z))
        uz_nom = [10 * rw[3] for rw in rows]  # upstream: u_z_nom = 10 * mu_row
        ok_ref = all(rw[0] @ u_ref + rw[1] @ un + ALPHA * rw[2] >= 0 for rw, un in zip(rows, uz_nom))
        if ok_ref:
            u, uz = u_ref, uz_nom
        else:
            self.n_act += 1
            ep._aeg = getattr(ep, "_aeg", 0) + 1
            uz_v = cp.Variable(3 * len(rows))
            if MODE == "brake":
                lam = cp.Variable(2)
                gl = np.array([[rw[0][:6] @ u_ref[:6], rw[0][6:] @ u_ref[6:]] for rw in rows])
                cons = [gl[k] @ lam + rows[k][1] @ uz_v[3 * k:3 * k + 3] + ALPHA * rows[k][2] >= 0 for k in range(len(rows))]
                cons += [lam >= 0, lam <= 1]
                obj = cp.Minimize(cp.sum_squares(lam - 1) + cp.sum_squares(uz_v - np.concatenate(uz_nom)))
            else:  # upstream weighting: motion 1/25, z 1
                uv = cp.Variable(12)
                cons = [rows[k][0] @ uv + rows[k][1] @ uz_v[3 * k:3 * k + 3] + ALPHA * rows[k][2] >= 0 for k in range(len(rows))]
                obj = cp.Minimize(cp.quad_form(uv - u_ref, np.eye(12) / 25.0) + cp.sum_squares(uz_v - np.concatenate(uz_nom)))
            prob = cp.Problem(obj, cons)
            try:
                prob.solve(solver=cp.OSQP)
            except Exception:  # noqa: BLE001
                pass
            if uz_v.value is None:  # infeasible / solver error (upstream: print + NameError) -> glue fallback
                self.n_fail += 1
                ep._aeg_fail = getattr(ep, "_aeg_fail", 0) + 1
                uz = uz_nom
                if MODE == "brake":  # stop each arm whose own command closes the worst pair
                    w = rows[int(np.argmin([rw[2] for rw in rows]))][0]
                    u = np.r_[u_ref[:6] * (w[:6] @ u_ref[:6] >= 0), u_ref[6:] * (w[6:] @ u_ref[6:] >= 0)]
                else:
                    u = u_ref
            else:
                uz = [uz_v.value[3 * k:3 * k + 3] for k in range(len(rows))]
                u = np.r_[np.clip(lam.value[0], 0, 1) * u_ref[:6], np.clip(lam.value[1], 0, 1) * u_ref[6:]] \
                    if MODE == "brake" else np.asarray(uv.value, float)
        for rw, uzk in zip(rows, uz):  # upstream z update: dz = (I - z z^T) u_z ; z += dz dt ; normalise
            z = rw[5] + project_matrix(rw[5]) @ uzk * DT
            zs[rw[4]] = z / np.linalg.norm(z)
        if ok_ref:
            return a
        out = np.array(a, np.float32, copy=True)
        for k_, (s, o, si) in enumerate(SIDE):
            xn = x[s] + u[6 * k_: 6 * k_ + 6] * DT
            jr = np.asarray(self.kin[s].ids.jrange[s], float)
            out[o:o + 5] = np.clip(xn[:5], jr[:, 0], jr[:, 1])
            out[si] = np.clip(xn[5], -S.SLIDE_MAX, S.SLIDE_MAX)
        return out
