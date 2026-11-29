"""Standalone AEGIS arm-arm safety filter for the real SO-101 bimanual robot (port of the sim layer used in the mixG evals).

Upstream: AEGIS / VLSA (arXiv 2512.11891, github THU-RCSCT/vlsa-aegis, MIT). aegis_cbf.py is a verbatim copy of the CBF
part of upstream main/utils.py; this file is glue only and is the same math as the sim version (v4 aegis/aegis_arm.py):

  * every link of one arm is a capsule (collision meshes of the SO-101 + Fin-Ray blade segments), taken from the sim
    MuJoCo arm models exported to geom/ (arm_L.mjb, arm_R.mjb, aegis_geom.json);
  * each capsule -> the ellipsoid that contains it; the closest NPAIR left/right pairs nearer than ACT get one CBF row;
  * QP (cvxpy + OSQP): stay as close as possible to the policy's joint/slide velocity, subject to the CBF rows;
  * input  = measured 14-d state, output = filtered 14-d action, both in the SAME layout/units as the policy:
      [L pan, lift, elbow, wrist_flex, wrist_roll, L gripper, R (same 6), L slide (m), R slide (m)]
    Grippers are never changed.

Usage (one call per 30 Hz control step, right before sending the command to the motors):

    from aegis_real import AegisReal
    aeg = AegisReal()                      # loads geom/ next to this file
    aeg.reset()                            # at the start of every episode / new instruction
    cmd = aeg.filter(state14, action14)    # action14 = the policy's action for this step

Requirements: see requirements.txt (the .mjb files need the exact mujoco version listed there).
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import time

import cvxpy as cp
import mujoco
import numpy as np

from aegis_cbf import compute_h_coeffs_3d, project_matrix, vector_hat  # upstream, verbatim

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = (("L", 0, 12), ("R", 6, 13))  # action layout: 5 arm joints at o, gripper at o + 5, slide at si


def _segdist(a0, a1, b0, b1):
    """Vectorised closest distance between segments a0a1 and b0b1 (broadcast over leading dims)."""
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    s = np.where(a > 1e-12, s, 0.0)
    t = np.where(e > 1e-12, (b * s + f) / np.maximum(e, 1e-12), 0.0)
    t_c = np.clip(t, 0, 1)
    s = np.where((t < 0) | (t > 1), np.where(a > 1e-12, np.clip((b * t_c - c) / np.maximum(a, 1e-12), 0, 1), 0.0), s)
    t = t_c
    w = a0 + d1 * s[..., None] - b0 - d2 * t[..., None]
    return np.sqrt(np.einsum("...k,...k->...", w, w))


class AegisReal:
    def __init__(self, geom_dir=None, mode="qp", alpha=10.0, margin=0.0, act=0.10, npair=6, dt=1.0 / 30.0, fast=True):
        """margin = extra clearance D in metres (the mixG evals used 0.0); dt = control period (30 Hz);
        fast=True: the same QP with cached compilation (fast=False rebuilds it every step, exactly as in the sim evals)."""
        g = geom_dir or os.path.join(HERE, "geom")
        meta = json.load(open(os.path.join(g, "aegis_geom.json")))
        self.mode, self.alpha, self.D, self.act, self.npair, self.dt = mode, float(alpha), float(margin), float(act), int(npair), float(dt)
        self.K_E, self.ZW = float(meta["K_E"]), int(meta["ZW"])
        self.slide_max = float(meta["slide_max"])
        self.arm = {}
        for s in ("L", "R"):
            ms = meta[s]
            mjb = os.path.join(g, f"arm_{s}.mjb")
            if not os.path.exists(mjb):  # shipped gzipped: unpack once next to it
                with gzip.open(mjb + ".gz", "rb") as fi, open(mjb, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
            m = mujoco.MjModel.from_binary_path(mjb)
            d = mujoco.MjData(m)
            d.qpos[:] = m.qpos0
            self.arm[s] = dict(m=m, d=d, qa=ms["qa"], qs=ms["qs"], gq=ms["grip_q"], dof=ms["dof"],
                               jr=np.asarray(ms["jrange"], float), caps=ms["caps"], segs=ms["segs"],
                               jp=np.zeros((3, m.nv)), jrot=np.zeros((3, m.nv)))
        self.z = {}
        self.n_steps = self.n_active = self.n_fail = 0
        self.last_ms = 0.0
        self.fast = fast
        self._qps = {}
        if fast and mode == "qp":  # compile the QP for every possible row count up front (first solves are slow)
            for n in range(1, self.npair + 1):
                self._qp_build(n)

    def _qp_build(self, n):
        uv, uz = cp.Variable(12), cp.Variable(3 * n)
        G, Bz = cp.Parameter((n, 12)), cp.Parameter((n, 3 * n))
        ah, ur, un = cp.Parameter(n), cp.Parameter(12), cp.Parameter(3 * n)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(uv - ur) / 25.0 + cp.sum_squares(uz - un)), [G @ uv + Bz @ uz + ah >= 0])
        self._qps[n] = (prob, uv, uz, G, Bz, ah, ur, un)
        G.value, Bz.value, ah.value = np.zeros((n, 12)), np.zeros((n, 3 * n)), np.ones(n)
        ur.value, un.value = np.zeros(12), np.zeros(3 * n)
        prob.solve(solver=cp.OSQP)  # warm-up: canonicalisation is cached from here on
        return self._qps[n]

    def _qp(self, rows, u_ref, uz_nom):
        n = len(rows)
        prob, uv, uz, G, Bz, ah, ur, un = self._qps.get(n) or self._qp_build(n)
        B = np.zeros((n, 3 * n))
        for k, rw in enumerate(rows):
            B[k, 3 * k:3 * k + 3] = rw[1]
        G.value = np.array([rw[0] for rw in rows])
        Bz.value = B
        ah.value = self.alpha * np.array([rw[2] for rw in rows])
        ur.value = u_ref
        un.value = np.concatenate(uz_nom)
        uz.value = uv.value = None
        return prob, uv, uz

    def reset(self):
        """New episode: forget the separating directions (upstream z_ij)."""
        self.z = {}

    # ------------------------------------------------------------------ geometry
    def _ells(self, s, x, grip):
        A_ = self.arm[s]
        m, d = A_["m"], A_["d"]
        d.qpos[A_["qa"]] = x[:5]
        d.qpos[A_["qs"]] = x[5]
        d.qpos[A_["gq"]] = grip
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        items = []
        for g, ax, hl, r in A_["caps"]:
            c = d.geom_xpos[g]
            a = d.geom_xmat[g].reshape(3, 3)[:, ax] * hl
            items.append((c - a, c + a, r, int(m.geom_bodyid[g])))
        for g0, g1, r in A_["segs"]:
            items.append((d.geom_xpos[g0].copy(), d.geom_xpos[g1].copy(), r, int(m.geom_bodyid[g0])))
        out = []
        jp, jr = A_["jp"], A_["jrot"]
        for A, B, r, b in items:
            c = 0.5 * (A + B)
            e = B - A
            hl = 0.5 * float(np.linalg.norm(e))
            u = e / (2 * hl) if hl > 1e-9 else np.array([1.0, 0.0, 0.0])
            t = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
            t /= np.linalg.norm(t)
            Re = np.stack([u, t, np.cross(u, t)], 1)
            sa = max(hl / np.sqrt(1 - 1 / self.K_E ** 2), hl + r) + 0.5 * self.D
            sb = self.K_E * r + 0.5 * self.D
            mujoco.mj_jac(m, d, jp, jr, c, b)
            out.append((c, Re, np.array([sa, sb, sb]), jp[:, A_["dof"]].copy(), jr[:, A_["dof"]].copy(), A, B, r))
        return out

    def min_clearance(self, state14):
        """Smallest left/right capsule clearance in metres at this state (for logging / an extra stop rule)."""
        x, g = self._split(state14)
        L, R = self._ells("L", x["L"], g["L"]), self._ells("R", x["R"], g["R"])
        return float(self._clear(L, R).min())

    @staticmethod
    def _split(state14):
        st = np.asarray(state14, float)
        x = {"L": np.r_[st[0:5], st[12]], "R": np.r_[st[6:11], st[13]]}
        return x, {"L": float(st[5]), "R": float(st[11])}

    @staticmethod
    def _clear(L, R):
        A1 = np.array([e[5] for e in L])[:, None]
        B1 = np.array([e[6] for e in L])[:, None]
        A2 = np.array([e[5] for e in R])[None]
        B2 = np.array([e[6] for e in R])[None]
        r1 = np.array([e[7] for e in L])[:, None]
        r2 = np.array([e[7] for e in R])[None]
        return _segdist(A1, B1, A2, B2) - r1 - r2

    # ------------------------------------------------------------------ filter
    def filter(self, state14, action14):
        """Measured state (14,) + policy action (14,) -> filtered action (14,). Any error -> the unfiltered action."""
        t0 = time.perf_counter()
        try:
            return self._filter(state14, action14)
        except Exception as e:  # noqa: BLE001
            print(f"AegisReal error {e!r}", flush=True)
            return np.asarray(action14, np.float32)
        finally:
            self.last_ms = 1e3 * (time.perf_counter() - t0)

    def _filter(self, state14, a):
        self.n_steps += 1
        a = np.asarray(a, np.float32)
        x, grip = self._split(state14)
        L, Rr = self._ells("L", x["L"], grip["L"]), self._ells("R", x["R"], grip["R"])
        cl = self._clear(L, Rr)
        zs, DT = self.z, self.dt
        idx = np.argsort(cl, axis=None)[: self.npair]
        pairs = [np.unravel_index(i, cl.shape) for i in idx if cl.flat[i] < self.act]
        for key in list(zs):
            if key not in pairs:
                del zs[key]
        if not pairs:
            return a
        u_ref = np.r_[(np.r_[a[0:5], a[12]] - x["L"]), (np.r_[a[6:11], a[13]] - x["R"])] / DT
        rows = []
        for key in pairs:
            pi, Ri, Qi, JpL, JrL = L[key[0]][:5]
            pj, Rj, Qj, JpR, JrR = Rr[key[1]][:5]
            z = zs.get(key)
            if z is None:
                z = (pj - pi) / (np.linalg.norm(pj - pi) + 1e-12)
                for _ in range(self.ZW):
                    mu = compute_h_coeffs_3d(pi, Qi, Ri, pj, Qj, Rj, z)[4]
                    z = z + (np.eye(3) - np.outer(z, z)) @ (10 * mu) * DT
                    z = z / np.linalg.norm(z)
            a_v, a_om, a_uz, h, mu = compute_h_coeffs_3d(pi, Qi, Ri, pj, Qj, Rj, z)
            gv, gw = a_v @ Ri.T, a_om @ Ri.T
            gL = gv @ JpL + gw @ JrL
            gR = -gv @ JpR + (gv @ vector_hat(pi - pj)) @ JrR - gw @ JrR + (mu @ vector_hat(z)) @ JrR
            rows.append((np.r_[gL, gR], a_uz, float(h), mu, key, z))
        uz_nom = [10 * rw[3] for rw in rows]
        ok_ref = all(rw[0] @ u_ref + rw[1] @ un + self.alpha * rw[2] >= 0 for rw, un in zip(rows, uz_nom))
        if ok_ref:
            u, uz = u_ref, uz_nom
        else:
            self.n_active += 1
            uz_v = cp.Variable(3 * len(rows))
            if self.mode == "brake":
                lam = cp.Variable(2)
                gl = np.array([[rw[0][:6] @ u_ref[:6], rw[0][6:] @ u_ref[6:]] for rw in rows])
                cons = [gl[k] @ lam + rows[k][1] @ uz_v[3 * k:3 * k + 3] + self.alpha * rows[k][2] >= 0 for k in range(len(rows))]
                cons += [lam >= 0, lam <= 1]
                obj = cp.Minimize(cp.sum_squares(lam - 1) + cp.sum_squares(uz_v - np.concatenate(uz_nom)))
            elif self.fast:  # same QP, compiled once per row count (cvxpy parameters) -> a few ms per solve
                prob, uv, uz_v = self._qp(rows, u_ref, uz_nom)
            else:
                uv = cp.Variable(12)
                cons = [rows[k][0] @ uv + rows[k][1] @ uz_v[3 * k:3 * k + 3] + self.alpha * rows[k][2] >= 0 for k in range(len(rows))]
                obj = cp.Minimize(cp.quad_form(uv - u_ref, np.eye(12) / 25.0) + cp.sum_squares(uz_v - np.concatenate(uz_nom)))
            if self.mode == "brake" or not self.fast:
                prob = cp.Problem(obj, cons)
            try:
                prob.solve(solver=cp.OSQP)
            except Exception:  # noqa: BLE001
                pass
            if uz_v.value is None:  # infeasible / solver error -> unfiltered (as in the sim evals)
                self.n_fail += 1
                uz = uz_nom
                if self.mode == "brake":
                    w = rows[int(np.argmin([rw[2] for rw in rows]))][0]
                    u = np.r_[u_ref[:6] * (w[:6] @ u_ref[:6] >= 0), u_ref[6:] * (w[6:] @ u_ref[6:] >= 0)]
                else:
                    u = u_ref
            else:
                uz = [uz_v.value[3 * k:3 * k + 3] for k in range(len(rows))]
                u = np.r_[np.clip(lam.value[0], 0, 1) * u_ref[:6], np.clip(lam.value[1], 0, 1) * u_ref[6:]] \
                    if self.mode == "brake" else np.asarray(uv.value, float)
        for rw, uzk in zip(rows, uz):
            z = rw[5] + project_matrix(rw[5]) @ uzk * DT
            zs[rw[4]] = z / np.linalg.norm(z)
        if ok_ref:
            return a
        out = a.copy()
        for k_, (s, o, si) in enumerate(SIDE):
            xn = x[s] + u[6 * k_: 6 * k_ + 6] * DT
            jr = self.arm[s]["jr"]
            out[o:o + 5] = np.clip(xn[:5], jr[:, 0], jr[:, 1])
            out[si] = np.clip(xn[5], -self.slide_max, self.slide_max)
        return out
