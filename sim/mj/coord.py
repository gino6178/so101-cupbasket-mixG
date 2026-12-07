"""nvcomp 11/25: space-time coordinator for the two ArmRunners (MJ_COORD=1; used with MJ_TOKEN=0 MJ_ROW_MUTEX=0).

Design (D:\\NV_comp\\v4res\\design_flyover.md):
  * prioritized planning in configuration space-time (Erdmann & Lozano-Perez 1987): a plan is committed only if its
    capsules (+ the held vessel) clear the partner's COMMITTED plan chain by D_SAFE at every time sample, with a +-T_PAD
    temporal padding (STAP); first committed = higher priority (Kimmel & Bekris 2016 master / slave);
  * the partner's chain = its current plan + the predicted follow-up (carry -> hover over the place -> home;
    place -> home), static at its end (Mainprice & Berenson 2013 / Li & Shah 2019: time-indexed occupancy);
  * candidates (StAC / MODAP: re-route only the carry): nominal carry, fly-over carries at tip heights FLY_Z, each
    with start delays DELAYS (waiting at the grasp = a staging pose on the arm's own side, RPP); the earliest finish
    wins (SIPP-like: earliest arrival over a 1-D set of paths x delays);
  * blocked (no candidate) -> hold and retry; blocked > BLK s while the partner waits on us -> the lower-priority arm
    retreats (lifts its vessel to the fly height / parks) so the higher one can go (deadlock breaker, PBS-style).
"""

import math
import os

import mujoco
import numpy as np

from . import planner as P
from . import scene as S

COORD = os.environ.get("MJ_COORD", "0") == "1"
D_SAFE = float(os.environ.get("MJ_COORD_D", 0.02))  # m capsule clearance required between the arms (+ held vessels)
T_PAD = float(os.environ.get("MJ_COORD_PAD", 0.25))  # s temporal padding around the partner's occupancy
DT = 0.1
HORIZON = float(os.environ.get("MJ_COORD_H", 20.0))
FLY_Z = tuple(float(v) for v in os.environ.get("MJ_COORD_FLY", "0.27,0.30").split(",") if v)
DELAYS = tuple(float(v) for v in os.environ.get("MJ_COORD_DELAYS", "0,0.5,1,1.5,2,3,4,6").split(","))
HOVER_T = float(os.environ.get("MJ_COORD_HOVER", 5.0))  # s a carrying partner stays over its place (align .. open2)
SHIELD_T = (0.2, 0.4, 0.6)  # s look-ahead of the slave's execution shield
SH_GRADE = float(os.environ.get("MJ_COORD_GRADE", 0.0))  # m: the slave slows linearly over this band above D_SAFE
SH_RMIN = float(os.environ.get("MJ_COORD_RMIN", 0.25))  # slowest graded rate (below: the hard stop decides)
SH_ACC = float(os.environ.get("MJ_COORD_SHACC", 5.0))  # 1/s: plan-clock rate ramp of the shield (0 = hard freeze)
BLEND = float(os.environ.get("MJ_BLEND", 0.3))  # s overlap of consecutive free-motion segments (0 = off)
SHIELD_EVERY = int(os.environ.get("MJ_COORD_SHEVERY", 3))  # control steps between shield checks (a freeze lasts as long)
BLK = float(os.environ.get("MJ_COORD_BLK", 1.5))
HOLD_T = float(os.environ.get("MJ_COORD_HOLD", 0.4))  # s a blocked arm holds before it re-decides
CHAIN = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
R_SEG = 0.012  # Fin-Ray blade segment sphere (capsules r 2 mm, half-length 8 mm)
RELEASED = ("open", "free", "drop", "up", "open2")
HOME_X = None  # set by install (run.HOME)
TUCK_LIFT = float(os.environ.get("MJ_COORD_TUCK", -0.6))  # rad: waiting pose = HOME with the shoulder pulled back
# (gripper ~13 cm behind the middle instead of 7 cm; 13 cm from the other arm's HOME instead of 4.8 cm - RPP's waiting
# place outside the other arm's paths)
STATS = {"decisions": 0, "fly": 0, "delay": 0, "blocked": 0, "retreat": 0, "ms": 0.0}


# ------------------------------------------------------------------ geometry
def _geom(kin, s):
    """Per arm: every collision MESH geom of the chain bodies as a capsule along its principal axis (radius covers the
    box cross-section), every Fin-Ray blade segment body as a sphere (r 12 mm). Cached on the Kin."""
    if hasattr(kin, "_cg"):
        return kin._cg
    m = kin.m
    bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{n}") for n in CHAIN}
    caps, segs = [], []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        bn = m.body(b).name
        if b in bodies and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            sz = np.array(m.geom_size[g], float)
            k = int(np.argmax(sz))
            rest = np.sort(np.delete(sz, k))
            r = float(np.hypot(rest[0], rest[1]))
            caps.append((g, k, max(0.0, float(sz[k]) - r), r))
        elif bn.startswith(f"{s}_") and "_seg" in bn and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            segs.append(g)
    # blade segments: one capsule per segment body between its two farthest pad capsules (r = pad r + half-length)
    mujoco.mj_kinematics(m, kin.d)
    by = {}
    for g in segs:
        by.setdefault(int(m.geom_bodyid[g]), []).append(g)
    pairs = []
    for b, gs in by.items():
        P_ = kin.d.geom_xpos[gs]
        dd = np.linalg.norm(P_[:, None] - P_[None], axis=-1)
        i, j = np.unravel_index(np.argmax(dd), dd.shape)
        pairs.append((gs[i], gs[j], float(m.geom_size[gs[0]][0] + m.geom_size[gs[0]][1])))
    segs = pairs
    kin._cg = (caps, segs)
    return kin._cg


def _caps(kin, s, xs, held):
    """xs (T,7) joint vectors, held = (flags (T,), vessel (pb, pt, r) in the gripper frame or None) ->
    A, B (T, N, 3), r (N,) capsules: mesh capsules, blade-segment spheres, held vessel (far away when not held)."""
    caps, segs = _geom(kin, s)
    d, m = kin.d, kin.m
    nc = len(caps) + len(segs)
    T = len(xs)
    A = np.zeros((T, nc + 1, 3))
    B = np.zeros((T, nc + 1, 3))
    hv = held[1]
    gq = kin.ids.grip_q[s] if hasattr(kin.ids, "grip_q") else None
    gi = np.array([c[0] for c in caps])
    ax = np.array([c[1] for c in caps])
    hl = np.array([c[2] for c in caps])
    for k, x in enumerate(xs):
        if k and held[0][k] == held[0][k - 1] and np.array_equal(x, xs[k - 1]):  # static stretch: copy
            A[k], B[k] = A[k - 1], B[k - 1]
            continue
        d.qpos[kin.qa] = x[:5]
        d.qpos[kin.qs] = x[5]
        if gq is not None:
            d.qpos[gq] = x[6]
        mujoco.mj_kinematics(m, d)
        c = d.geom_xpos[gi]
        Rm = d.geom_xmat[gi].reshape(-1, 3, 3)
        a = Rm[np.arange(len(gi)), :, ax] * hl[:, None]
        A[k, : len(caps)], B[k, : len(caps)] = c - a, c + a
        if segs:
            A[k, len(caps): nc] = d.geom_xpos[[p_[0] for p_ in segs]]
            B[k, len(caps): nc] = d.geom_xpos[[p_[1] for p_ in segs]]
        if hv is not None and held[0][k]:
            tip, R = kin.fk(x[:6])
            A[k, nc], B[k, nc] = tip + R @ hv[0], tip + R @ hv[1]
        else:
            A[k, nc] = B[k, nc] = np.array([50.0 + 10 * (s == "R"), 50.0, 50.0])
    r = np.r_[[c[3] for c in caps], [p_[2] for p_ in segs], hv[2] if hv is not None else 0.0]
    return A, B, r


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


def _clear(Ca, Cb):
    """Min capsule clearance between arm caps Ca=(A,B,r) [T,N] and Cb [T,M] sampled pairwise (same T) -> (T,)."""
    A1, B1, r1 = Ca
    A2, B2, r2 = Cb
    c1, c2 = 0.5 * (A1 + B1), 0.5 * (A2 + B2)
    e1, e2 = B1 - A1, B2 - A2
    h1 = 0.5 * np.sqrt(np.einsum("tnk,tnk->tn", e1, e1)) + r1[None]
    h2 = 0.5 * np.sqrt(np.einsum("tnk,tnk->tn", e2, e2)) + r2[None]
    dc = c1[:, :, None] - c2[:, None]
    lb = np.sqrt(np.einsum("tnmk,tnmk->tnm", dc, dc)) - h1[:, :, None] - h2[:, None]  # (T,N,M) lower bound
    out = lb.min((1, 2))
    cand = lb < np.minimum(out[:, None, None] + 2 * 0.06, D_SAFE + 0.02)  # only pairs that can be the closest / close
    ti, ni, mi = np.nonzero(cand)
    if len(ti):
        dd = _segdist(A1[ti, ni], B1[ti, ni], A2[ti, mi], B2[ti, mi]) - r1[ni] - r2[mi]
        ex = np.full(lb.shape, np.inf)
        ex[ti, ni, mi] = dd
        out = np.where(ex.min((1, 2)) < np.inf, ex.min((1, 2)), out)
    return out


# ------------------------------------------------------------------ timelines
def _held_geom(arm):
    """Held vessel (pb, pt, r) in the gripper frame from the live state, or None."""
    if arm.k >= len(arm.tasks):
        return None
    i, _ = arm.tasks[arm.k]
    ep = arm.ep
    c, q = ep.vessel(i)
    x = ep.arm_x(arm.s)
    tip, R = arm.kin.fk(x)
    if np.linalg.norm(c[:2] - tip[:2]) > 0.08 or c[2] < tip[2] - 0.12:
        return None
    Rv = np.zeros(9)
    mujoco.mju_quat2Mat(Rv, q)
    g = S.GEO[S.OBJ_TYPE[i]]
    top = c + Rv.reshape(3, 3)[:, 2] * g["h"]
    return R.T @ (c - tip), R.T @ (top - tip), float(g["r_top"])


def _now_x(arm):
    """Measured joints + slide + gripper (Isaac: the snapshot; MuJoCo: qpos; else the plan's end command)."""
    ep = arm.ep
    x = ep.arm_x(arm.s)
    try:
        sn = getattr(getattr(ep, "script", None), "snap", None)
        if sn is not None and "grip" in sn:
            grip = float(sn["grip"][arm.s][ep.row])
        else:
            grip = float(ep.d.qpos[ep.ids.grip_q[arm.s]])
    except Exception:  # noqa: BLE001
        grip = arm.plan.at(arm.plan.T)[1][6] if arm.plan is not None else P.GRIP_OPEN
    return np.r_[x, grip]


def _chain(arm, plan, t0, stage, ts, hv):
    """Joint vectors (T,7) + held flags of an arm at absolute times ts: `plan` from t0, then the predicted follow-up of
    `stage` (carry: hover HOVER_T, then home; place: home), static at the end."""
    xs = np.zeros((len(ts), 7))
    hd = np.zeros(len(ts), bool)
    if plan is None:
        xs[:] = _now_x(arm)
        return xs, hd
    end = plan.at(plan.T)[1]
    t_end = t0 + plan.T
    fol = []  # (t_start, T, fn, held)
    tt = t_end
    if stage in ("carry", "wait_row"):
        fol.append((tt, HOVER_T, lambda s, e=end: e, True))
        tt += HOVER_T
    if stage in ("carry", "wait_row", "place"):
        home = np.r_[tuck_x(), 0.0, P.GRIP_OPEN]
        T, fn = P.joint_seg(np.r_[end[:6], P.GRIP_OPEN], home)
        fol.append((tt, T, fn, False))
    last = fol[-1][2](1.0) if fol else end
    for k, t in enumerate(ts):
        if t <= t_end:
            name, x = plan.at(max(0.0, t - t0))
            xs[k] = x
            hd[k] = hv is not None and (stage in ("carry", "wait_row") or (stage == "place" and name not in RELEASED)
                                        or (stage == "pick" and name == "lift"))
            continue
        for ts_, T, fn, h in fol:
            if t <= ts_ + T:
                xs[k] = fn(min(1.0, (t - ts_) / T))
                hd[k] = h and hv is not None
                break
        else:
            xs[k] = last
            hd[k] = False if fol else (hv is not None and stage in ("carry", "wait_row"))
    return xs, hd


def _other(arm):
    arms = getattr(arm.ep, "arms", None)
    if not arms:
        return None
    for s, a in arms.items():
        if s != arm.s:
            return a
    return None


# ------------------------------------------------------------------ decision
WARP = os.environ.get("MJ_WARP", "0") == "1"  # yield by slowing along the path instead of a wait prefix
WARP_K = float(os.environ.get("MJ_WARP_K", 3.0))  # the slow-down spreads a delay dl over WARP_K x dl seconds
WARP_RMIN = float(os.environ.get("MJ_WARP_RMIN", 0.3))  # slowest plan-clock rate a warp may use
WARP_SPLICE = float(os.environ.get("MJ_WARP_SPLICE", 2.0))  # s: largest delay a moving splice may absorb


def _smoother(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def warp_plan(pl, dl):
    """The plan delayed by dl WITHOUT stopping (path-velocity decomposition, Kant & Zucker 1986): the plan clock
    tau(t) = t - dl * S(t / W) (S quintic smoothstep: rate 1 -> >= 1 - 1.875 dl / W -> 1, continuous acceleration)
    and tau = t - dl after W. The path is unchanged; it ends dl later, exactly like a wait prefix of dl."""
    T = pl.T
    W = min(WARP_K * dl, T + dl)
    if dl <= 0 or W <= 0 or 1.0 - 1.875 * dl / W < WARP_RMIN:
        return None
    tw = W - dl  # plan time reached at the end of the warp window
    rr = np.linspace(0.0, W, 600)
    uu = rr - dl * np.array([_smoother(r / W) for r in rr])

    def inv(u):
        return float(np.interp(u, uu, rr))

    def tau(r):
        return r - dl * _smoother(r / W)

    out = P.Plan()
    a = 0.0
    for idx, (nm, Tk, fn) in enumerate(pl.segs):
        b = a + Tk
        if a >= tw - 1e-9:
            out.segs.append((nm, Tk, fn))
            a = b
            continue
        vc, ac = _seg_caps(fn, Tk)
        flow = getattr(fn, "_flow", False)
        e = min(b, tw)
        ra, re_ = inv(a), (W if e >= tw - 1e-9 else inv(e))
        out.segs.append((nm, max(re_ - ra, 1e-3), _tag(lambda s, fn=fn, a=a, Tk=Tk, ra=ra, d=re_ - ra:
                                                       fn(min(1.0, max(0.0, (tau(ra + s * d) - a) / Tk))), vc, ac, flow)))
        if b > tw + 1e-9:  # the rest of this segment at the normal clock
            out.segs.append((nm, b - tw, _tag(lambda s, fn=fn, a=a, Tk=Tk, tw=tw, d=b - tw:
                                              fn(min(1.0, (tw - a + s * d) / Tk)), vc, ac, True)))
        a = b
    out._brake = getattr(pl, "_brake", T - EARLY) + dl
    return out


RESPECT = float(os.environ.get("MJ_RESPECT", 0.0))  # s: the master first plans around the slave's COMMITTED chain
# (as a slave would) and takes that if it costs at most this much delay - it does not cut through a slave that is
# mid-motion (the slave froze in its path, both stopped ~3 s until a retreat, MuJoCo 11/26)


def choose(arm, t, cands, stage, improve=False, delays=None, warp_only=False, as_slave=False):
    """cands: list of Plan (start now). Returns (plan with optional wait prefix, info) or (None, info) if blocked.
    WARP: a delay is first tried as a slow-down along the path (no stop); warp_only: never a standing wait."""
    if RESPECT > 0 and not as_slave and not improve and _other(arm) is not None and is_master(arm):
        dl_r = tuple(d for d in (DELAYS if delays is None else delays) if d <= RESPECT)
        pl, info = choose(arm, t, cands, stage, improve, dl_r, warp_only, as_slave=True)
        if pl is not None:
            STATS["respect"] = STATS.get("respect", 0) + 1
            return pl, info
    import time as _time

    DELAYS_ = DELAYS if delays is None else delays
    t_w = _time.perf_counter()
    STATS["decisions"] += 1
    o = _other(arm)
    if o is None:
        return cands[0], {"delay": 0.0, "k": 0}
    n = int(HORIZON / DT)
    pad = int(round(T_PAD / DT))
    tp = t + np.arange(-pad, n + int(max(DELAYS) / DT) + pad + 1) * DT
    hv_o = _held_geom(o)
    mst = is_master(arm) and not as_slave
    if mst:  # master: the slave yields (its shield) -> only its CURRENT pose has to be clear (Kimmel / MODAP)
        xo, ho = _chain(o, None, t, o.stage, tp, hv_o)
        ho[:] = hv_o is not None and o.stage in ("carry", "wait_row", "pick", "place")
    else:
        xo, ho = _chain(o, o.plan, o.t0, o.stage, tp, hv_o)
    Co = _caps(o.kin, o.s, xo, (ho, hv_o))
    hv = _held_geom(arm)
    x_now = _now_x(arm)
    Cs = _caps(arm.kin, arm.s, x_now[None], (np.array([hv is not None and stage in ("carry", "place")]), hv))
    # static own pose vs the partner over the whole padded window: how long can we wait here safely
    Csr = tuple(np.repeat(c, len(tp), 0) if c.ndim == 3 else c for c in Cs)
    c_static = _clear(Csr, Co)
    c_now = float(c_static[pad])
    need = min(D_SAFE, c_now - 0.005)
    best, alt = None, None
    dmax = int(round(max(DELAYS) / DT))
    offs = np.arange(-pad, dmax + pad + 1)  # partner index = pad + k + off for own sample k
    # bounding spheres of the partner per time sample (prefilter)
    cen_o = 0.5 * (Co[0] + Co[1]).mean(1)
    rad_o = (np.linalg.norm(0.5 * (Co[0] + Co[1]) - cen_o[:, None], axis=-1) + 0.5 * np.linalg.norm(Co[1] - Co[0], axis=-1)
             + Co[2][None]).max(1)
    rad_o = np.where(cen_o[:, 0] > 20, -1e3, rad_o)
    def _M(pl):
        ts = t + np.arange(n) * DT
        xs, hs = _chain(arm, pl, t, stage, ts, hv)
        Cc = _caps(arm.kin, arm.s, xs, (hs, hv))
        cen = 0.5 * (Cc[0] + Cc[1])
        ok = cen[..., 0] < 20  # the collapsed (not held) vessel slot
        cen_c = np.where(ok[..., None], cen, np.nan)
        cc = np.nanmean(cen_c, 1)
        rc = (np.where(ok, np.linalg.norm(cen - cc[:, None], axis=-1) + 0.5 * np.linalg.norm(Cc[1] - Cc[0], axis=-1)
                       + Cc[2][None], 0)).max(1)
        kk = np.arange(n)[:, None]
        jj = np.clip(pad + kk + offs[None], 0, len(tp) - 1)  # (n, L)
        bound = np.linalg.norm(cc[:, None] - cen_o[jj], axis=-1) - rc[:, None] - rad_o[jj]
        M = np.full(jj.shape, np.inf)
        near = np.nonzero(bound < need + 0.01)
        if len(near[0]):
            ki, li = near
            jn = jj[ki, li]
            Ca = (Cc[0][ki], Cc[1][ki], Cc[2])
            Cb = (Co[0][jn], Co[1][jn], Co[2])
            M[ki, li] = _clear(Ca, Cb)
        M[:2] = np.inf  # the first 0.2 s are not controllable
        return M

    for kc, pl in enumerate(cands):
        M = _M(pl)
        if improve:  # a leave move (home / park): better than staying here even if not fully clear
            c0 = float(M[:, 0: 2 * pad + 1].min())
            if c0 > c_static[pad:].min() + 0.005 and (alt is None or c0 > alt[3]):
                alt = (pl.T, kc, 0.0, c0)
        can_wait = not warp_only
        for dl in DELAYS_:
            dk = int(round(dl / DT))
            if dk > 0 and WARP:  # the same delay absorbed by slowing down along the path (no stop) - same finish
                wp = warp_plan(pl, dl)
                if wp is not None:
                    cw = float(_M(wp)[:, 0: 2 * pad + 1].min())
                    if cw >= need:
                        if best is None or dl + pl.T < best[0]:
                            best = (dl + pl.T, kc, dl, cw, wp)
                        break
            if dk > 0 and c_static[: pad + dk + pad + 1].min() < need:  # cannot wait that long here
                can_wait = False
                if not WARP:
                    break
            if dk > 0 and not can_wait:
                continue
            # own sample k at absolute index pad + dk + k; partner window +-pad around it -> offsets dk-pad .. dk+pad
            cmin = float(M[:, dk: dk + 2 * pad + 1].min())
            if cmin >= need:
                cost = dl + pl.T
                if best is None or cost < best[0]:
                    best = (cost, kc, dl, cmin)
                break  # a longer delay of the same candidate only finishes later
    STATS["ms"] += (_time.perf_counter() - t_w) * 1000
    lg = arm.ep.__dict__.setdefault("_clog", [])
    if len(lg) < 120:
        lg.append({"t": round(t, 2), "s": arm.s, "st": stage, "o": f"{o.stage}/{o.plan.at(t - o.t0)[0] if o.plan else '-'}",
                   "nc": len(cands), "m": int(mst), "c_now": round(c_now, 3), "ok": best is not None,
                   "k": best[1] if best else None, "dl": best[2] if best else None,
                   "ms": round((_time.perf_counter() - t_w) * 1000)})
    if best is None and alt is not None:
        best = alt
        STATS["improve"] = STATS.get("improve", 0) + 1
    if best is None:
        return None, {"c_now": c_now}
    _, kc, dl, cmin = best[:4]
    pl = cands[kc]
    if len(best) > 4:
        STATS["warp"] = STATS.get("warp", 0) + 1
        return best[4], {"delay": dl, "k": kc, "cmin": cmin, "warp": True}
    if dl > 0:
        x0 = pl.at(0.0)[1]
        q = P.Plan()
        q.add("wait", dl, lambda s, x0=x0: x0)
        q.segs += pl.segs
        q._brake = dl + getattr(pl, "_brake", pl.T - EARLY)
        pl = q
    return pl, {"delay": dl, "k": kc, "cmin": cmin}


def _held_any(arm):
    """Like _held_geom but for ANY vessel hanging lifted in the gripper (policy mode: the task index never advances)."""
    ep = arm.ep
    x = ep.arm_x(arm.s)
    tip, R = arm.kin.fk(x)
    best = None
    for i in range(len(S.OBJ_TYPE)):
        try:
            c, q = ep.vessel(i)
        except Exception:  # noqa: BLE001
            continue
        d = float(np.linalg.norm(c[:2] - tip[:2]))
        if d <= 0.08 and c[2] >= tip[2] - 0.12 and c[2] > 0.015 and (best is None or d < best[0]):
            best = (d, i, c, q)
    if best is None:
        return None
    _, i, c, q = best
    Rv = np.zeros(9)
    mujoco.mju_quat2Mat(Rv, np.asarray(q, float))
    g = S.GEO[S.OBJ_TYPE[i]]
    top = c + Rv.reshape(3, 3)[:, 2] * g["h"]
    return R.T @ (c - tip), R.T @ (top - tip), float(g["r_top"])


def live_clear_any(arms):
    """Arm-arm capsule clearance at the measured state, held vessels found by proximity (policy and oracle alike)."""
    C = []
    for s, a in arms.items():
        hv = _held_any(a)
        C.append(_caps(a.kin, s, _now_x(a)[None], (np.array([hv is not None]), hv)))
    return float(_clear(C[0], C[1])[0])


def live_clear(arms):
    """Capsule-model clearance of the two arms at their measured state (diagnostics)."""
    C = []
    for s, a in arms.items():
        hv = _held_geom(a)
        C.append(_caps(a.kin, s, _now_x(a)[None], (np.array([hv is not None]), hv)))
    return float(_clear(C[0], C[1])[0])


def pop_stats():
    out = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in STATS.items()}
    for k in STATS:
        STATS[k] = 0.0 if isinstance(STATS[k], float) else 0
    return out


def tuck_x():
    x = np.array(HOME_X, float).copy()
    x[1] += TUCK_LIFT
    return x


def _tuck_plan(arm):
    """Park / go home to the tucked waiting pose (slide to 0) instead of HOME while the partner still works."""
    x = arm.ep.arm_x(arm.s)
    pl = P.Plan()
    T, fn = P.joint_seg(np.r_[x, P.GRIP_OPEN], np.r_[tuck_x(), 0.0, P.GRIP_OPEN])
    pl.add("park", T, fn)
    return pl


def _hold(arm, t, grip):
    x = arm.ep.arm_x(arm.s)
    pl = P.Plan()
    pl.add("wait", HOLD_T, lambda s, x=np.r_[arm.q_cmd, x[5], grip]: x)
    arm.plan, arm.t0 = pl, t


def _rank(arm):
    return {"place": 0, "carry": 1, "wait_row": 1, "pick": 2, "home": 2, "home_wait": 2}.get(arm.stage, 3)


def is_master(arm):
    """Priority (Kimmel & Bekris master / slave): placing > carrying (earlier committed carry first) > the rest;
    ties -> the earlier committed plan, then L."""
    o = _other(arm)
    if o is None:
        return True
    ra, ro = _rank(arm), _rank(o)
    if ra != ro:
        return ra < ro
    ta, to = getattr(arm, "_commit_t", 1e9), getattr(o, "_commit_t", 1e9)
    if ta != to:
        return ta < to
    return arm.s == "L"


def shield(arm, t, dt):
    """Execution monitor (RoboBallet-style veto / our D4RT zone in Isaac). Every SHIELD_EVERY steps it decides STOP or
    GO: the slave stops if its next SHIELD_T s come closer than D_SAFE to the master's predicted chain; the master stops
    only for the slave's CURRENT pose (imminent contact) and, if that lasts > BLK, makes the slave retreat. The plan
    clock then runs at rate r, ramped toward 0 / 1 at SH_ACC per s (smooth slow-down / restart, Ruckig-style) instead
    of a hard freeze (SH_ACC <= 0: hard)."""
    if arm.plan is None or t - arm.t0 >= arm.plan.T:
        arm._srate, arm._sh_stop = 1.0, False
        return False
    arm._shk = (getattr(arm, "_shk", -1) + 1) % SHIELD_EVERY
    if arm._shk == 0:
        arm._sh_stop = _shield_eval(arm, t)
        if (arm._sh_stop and WARP and SH_REWARP and not is_master(arm) and getattr(arm, "_srate", 1.0) > 0.5
                and t - getattr(arm, "_rw_t", -9.0) > 0.5):
            arm._rw_t = t
            if _rewarp(arm, t):  # re-timed (slower, same path) so that it clears the master: no freeze
                arm._sh_stop = False
    stop = getattr(arm, "_sh_stop", False)
    r = getattr(arm, "_srate", 1.0)
    tgt = 0.0 if stop else 1.0
    if SH_GRADE > 0 and not stop and getattr(arm, "_sh_worst", 9.0) < D_SAFE + SH_GRADE:  # slow down early, softly
        tgt = max(SH_RMIN, (arm._sh_worst - D_SAFE) / SH_GRADE)
    r = tgt if SH_ACC <= 0 else r + float(np.clip(tgt - r, -SH_ACC * dt, SH_ACC * dt))
    arm._srate = r
    if r < 1.0:
        arm.t0 += (1.0 - r) * dt
        return True
    return False


def _shield_eval(arm, t):
    mst = is_master(arm)
    name = arm.plan.at(t - arm.t0)[0]
    if name in ("wait", "hold", "retreat"):
        return False
    o = _other(arm)
    pad = int(round(T_PAD / DT))
    hv, hv_o = _held_geom(arm), _held_geom(o)
    tau = np.array(SHIELD_T)
    xs = np.array([arm.plan.at(t - arm.t0 + u)[1] for u in tau])
    hs = np.full(len(tau), hv is not None and arm.stage in ("carry", "wait_row", "place", "pick"))
    Ca = _caps(arm.kin, arm.s, xs, (hs, hv))
    tp = t + np.arange(-pad, int(round(tau[-1] / DT)) + pad + 1) * DT
    xo, ho = _chain(o, None if mst else o.plan, t if mst else o.t0, o.stage, tp, hv_o)
    if mst:
        ho[:] = hv_o is not None and o.stage in ("carry", "wait_row", "pick", "place")
    Co = _caps(o.kin, o.s, xo, (ho, hv_o))
    x_now = _now_x(arm)
    C0 = _caps(arm.kin, arm.s, x_now[None], (hs[:1], hv))
    c_now = float(_clear(C0, tuple(c[pad:pad + 1] if c.ndim == 3 else c for c in Co))[0])
    worst = 9.0
    for k, u in enumerate(tau):
        j0 = int(round(u / DT))
        sl = slice(j0, j0 + 2 * pad + 1)
        Cw = (Co[0][sl], Co[1][sl], Co[2])
        Ck = tuple(np.repeat(c[k:k + 1], Cw[0].shape[0], 0) if c.ndim == 3 else c for c in Ca)
        worst = min(worst, float(_clear(Ck, Cw).min()))
    arm._sh_worst = worst if (not mst and worst < c_now) else 9.0
    if worst < (0.5 * D_SAFE if mst else D_SAFE) and worst < c_now:
        STATS["shield_m" if mst else "shield"] = STATS.get("shield_m" if mst else "shield", 0) + 1
        if mst:
            if getattr(arm, "_blk0", None) is None:
                arm._blk0 = t
            _deadlock(arm, t)
        return True
    if mst and getattr(arm, "_blk0", None) is not None:
        arm._blk0 = None
    return False


# ------------------------------------------------------------------ smoothing
NOBLEND_INTO = {"close", "settle", "lower", "open", "drop", "wait", "hook_wait", "unhook", "hold"}
NOBLEND_FROM = {"close", "settle", "open", "drop", "wait", "hook_wait", "hold"}


def _blendable(a, b):
    """Free-motion boundary: the arm need not stop. Grasp (close / settle), release (open), the gated aim before
    lowering into the basket and waits keep their stop; the gripper may open (open2) while the arm moves on."""
    if RETIME and (b[0] in RT_STOP_INTO or a[0] in RT_STOP_FROM):
        return False
    if RETIME and b[0] == "lower" and a[0] == "align":  # retimed: the aim flows into the lowering (the release
        # still waits at rest: lower -> open keeps its stop, Isaac's open gate checks convergence there)
        return True
    return a[0] not in NOBLEND_FROM and b[0] not in NOBLEND_INTO


def blend(pl, tau=None):
    """Overlap consecutive free-motion segments by tau s (superposed rest-to-rest quintics = the arm does not stop at
    the boundary; corner rounding <~1 cm). Grasp / release / gated segments keep their full stop."""
    if RETIME:
        return retime(pl)
    tau = BLEND if tau is None else tau
    if pl is None or tau <= 0 or len(pl.segs) < 2:
        return pl
    segs = pl.segs
    out = P.Plan()
    i = 0
    while i < len(segs):
        j = i
        while j + 1 < len(segs) and _blendable(segs[j], segs[j + 1]):
            j += 1
        if j == i:
            out.segs.append(segs[i])
            i += 1
            continue
        ch = segs[i:j + 1]
        starts = [0.0]
        for k in range(1, len(ch)):
            ov = min(tau, 0.45 * ch[k - 1][1], 0.45 * ch[k][1])
            starts.append(starts[-1] + ch[k - 1][1] - ov)
        T_tot = starts[-1] + ch[-1][1]
        base = [c[2](0.0) for c in ch]

        def X(tt, ch=ch, starts=starts, base=base):
            x = base[0].copy()
            for (_, T_, fn), s0, b in zip(ch, starts, base):
                x = x + (fn(min(1.0, max(0.0, (tt - s0) / T_))) - b)
            return x

        cuts = [0.0] + [0.5 * (starts[k] + starts[k - 1] + ch[k - 1][1]) for k in range(1, len(ch))] + [T_tot]
        for k, (nm, _, _) in enumerate(ch):
            a_, b_ = cuts[k], cuts[k + 1]
            out.add(nm, b_ - a_, lambda s, a_=a_, b_=b_, X=X: X(a_ + s * (b_ - a_)))
        STATS["blend"] = STATS.get("blend", 0) + len(ch) - 1
        i = j + 1
    return out


# ------------------------------------------------------------------ whole-path retiming (TOPP-style)
RETIME = os.environ.get("MJ_RETIME", "0") == "1"
RT_V = float(os.environ.get("MJ_RT_V", 1.0))  # x each segment's ORIGINAL peak speed (1.875 L / T of its quintic)
RT_A = float(os.environ.get("MJ_RT_A", 1.0))  # x each segment's original peak acceleration (5.77 L / T^2)
RT_SIG = float(os.environ.get("MJ_RT_SIG", 0.02))  # corner rounding: Gaussian sigma along the path (rad-equivalent)
RT_JW = float(os.environ.get("MJ_RT_JW", 0.12))  # s box filter on the speed profile (bounded jerk, like the quintics)
RT_ALAT = float(os.environ.get("MJ_RT_ALAT", 3.0))  # rad/s^2 curvature (lateral) acceleration allowed at least - the
# original quintics never slowed for curvature at all; the corners at the junctions are what this limits
RT_STOP_INTO = set(v for v in os.environ.get("MJ_RT_STOP_INTO", "").split(",") if v)  # keep a stop before these
RT_STOP_FROM = set(v for v in os.environ.get("MJ_RT_STOP_FROM", "").split(",") if v)  # ... and after these
RT_SEGF = {a.split(":")[0]: (float(a.split(":")[1]), float(a.split(":")[2]))  # name:v_factor:a_factor,...
           for a in os.environ.get("MJ_RT_SEGF", "").split(",") if a.count(":") == 2}
RT_TILT = float(os.environ.get("MJ_RT_TILT", 0.0))  # deg: a held vessel tilted more than this (a marginal grasp)
# keeps the original quintic timing while held (fast retimed carries shook such vessels out - MuJoCo 11/25)
_GENTLE = {"on": False}
RT_VH = float(os.environ.get("MJ_RT_VH", 1.0))  # holding a vessel: x speed cap
RT_AH = float(os.environ.get("MJ_RT_AH", 1.0))  # holding: x acceleration cap
RT_ALATH = float(os.environ.get("MJ_RT_ALATH", 3.0))  # holding: lateral acceleration floor
W6 = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 4.0])  # path metric: joints in rad, slide 1 m = 4 rad (~25 cm lever)
_RT_DT = 0.005


def _seg_caps(fn, T, Q=None):
    """(peak speed, peak acceleration) of an original rest-to-rest quintic segment along the W6 path (or the caps a
    retimed / sliced piece inherited)."""
    if hasattr(fn, "_vcap"):
        return fn._vcap, fn._acap
    if Q is None:
        Q = np.array([fn(s) for s in np.linspace(0.0, 1.0, 24)])
    L = float(np.linalg.norm(np.diff(Q[:, :6] * W6, axis=0), axis=1).sum())
    return RT_V * 1.875 * L / T, RT_A * 5.7735 * L / T ** 2


def _tag(fn, vc, ac, flow=False):
    fn._vcap, fn._acap, fn._flow = vc, ac, flow
    return fn


class _RTRun:
    """One retimed chain: smoothed path Y(lam) (W6 metric) + grip G(lam), time law lam(t), grip events overlaid in
    time (a gripper-only segment such as open2 runs WHILE the arm moves on)."""

    def __init__(self, ch, v0):
        Ys, Gs, labs, caps, events = [], [], [], [], []
        for k, (nm, T, fn) in enumerate(ch):
            n = int(np.clip(T * 60, 12, 400))
            Q = np.array([fn(s) for s in np.linspace(0.0, 1.0, n)])
            caps.append(_seg_caps(fn, T, Q))
            L6 = float(np.linalg.norm(np.diff(Q[:, :6] * W6, axis=0), axis=1).sum())
            if L6 < 1e-4:
                events.append((k, nm, T, fn, len(Ys)))  # at the path position before path piece len(Ys)
                continue
            st = 1 if Ys else 0
            Ys.append(Q[st:, :6] * W6)
            Gs.append(Q[st:, 6])
            labs.append(np.full(len(Q) - st, k))
        self.ok = bool(Ys)
        if not self.ok:
            return
        # a short piece timed by its t_min floor (raise 1 cm, free, align) would cap the cruise far below the planner's
        # speed limits: it inherits its faster neighbours' caps (the per-joint / slide limits below still hold)
        caps = list(caps)
        for k, (nm, T, fn) in enumerate(ch):
            if T <= 0.61 and not hasattr(fn, "_vcap"):
                nb = [caps[j] for j in (k - 1, k + 1) if 0 <= j < len(ch) and ch[j][1] > 0.61]
                if nb:
                    caps[k] = (max(caps[k][0], max(c_[0] for c_ in nb)), max(caps[k][1], max(c_[1] for c_ in nb)))
        self.caps = caps
        Y, G, lab = np.concatenate(Ys), np.concatenate(Gs), np.concatenate(labs)
        dl = np.linalg.norm(np.diff(Y, axis=0), axis=1)
        keep = np.r_[True, dl > 1e-9]
        Y, G, lab = Y[keep], G[keep], lab[keep]
        c = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
        Lam = c[-1]
        h = min(0.004, Lam / 30)
        lu = np.linspace(0.0, Lam, max(int(Lam / h) + 1, 31))
        Yu = np.stack([np.interp(lu, c, Y[:, j]) for j in range(6)], 1)
        Gu = np.interp(lu, c, G)
        labu = lab[np.clip(np.searchsorted(c, lu, side="right") - 1, 0, len(lab) - 1)]
        # corner rounding: Gaussian along the path, odd reflection keeps the end points and the end tangents
        sg = RT_SIG / max(lu[1] - lu[0], 1e-9)
        r = int(min(3 * sg, len(lu) - 2))
        if r >= 1 and RT_SIG > 0:
            kx = np.arange(-r, r + 1)
            ker = np.exp(-0.5 * (kx / sg) ** 2)
            ker /= ker.sum()
            Yp = np.concatenate([2 * Yu[0] - Yu[r:0:-1], Yu, 2 * Yu[-1] - Yu[-2:-r - 2:-1]])
            Yu = np.stack([np.convolve(Yp[:, j], ker, mode="valid") for j in range(6)], 1)
        ls = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Yu, axis=0), axis=1))]
        ls = ls + np.arange(len(ls)) * 1e-9  # strictly increasing
        self.Y, self.G, self.ls, self.lab = Yu, Gu, ls, labu
        # speed limits per path sample
        tg = np.gradient(Yu, ls, axis=0)
        tn = tg / np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
        kap = np.linalg.norm(np.gradient(tn, ls, axis=0), axis=1)
        hold = Gu < 0  # a vessel in the soft jaws: gentler (the quintic hit its peak acceleration only for an
        # instant; the retimed profile holds it -> slipped vessels in the carry, MuJoCo 11/25 rt1)
        fv = np.array([RT_SEGF.get(ch[k][0], (1.0, 1.0))[0] for k in labu])
        fa = np.array([RT_SEGF.get(ch[k][0], (1.0, 1.0))[1] for k in labu])
        vc = np.array([caps[k][0] for k in labu]) * np.where(hold, RT_VH, 1.0) * fv
        ac = np.array([caps[k][1] for k in labu]) * np.where(hold, RT_AH, 1.0) * fa
        alat = np.where(hold, RT_ALATH, RT_ALAT)
        vl = np.where(Gu[:, None] < 0, P.V_JOINT_HELD, P.V_JOINT) * np.ones((1, 5))
        vl = np.c_[vl, np.full(len(Gu), P.V_SLIDE)] * W6
        vd = (vl / np.maximum(np.abs(tn), 1e-6)).min(1)
        vmax = np.minimum(np.minimum(vc, vd), np.sqrt(np.maximum(ac, alat) / np.maximum(kap, 1e-6)))
        vmax = np.maximum(vmax, 1e-3)
        n = len(ls)
        v = vmax.copy()
        v[0] = min(v0, vmax[0]) if v0 > 0 else 0.0
        v[-1] = 0.0
        d = np.diff(ls)
        for i in range(n - 1):  # forward (acceleration)
            v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * ac[i] * d[i]))
        for i in range(n - 2, 0, -1):  # backward (braking)
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * ac[i] * d[i]))
        v[0] = max(v[0], 0.0)
        dt = 2 * d / np.maximum(v[:-1] + v[1:], 1e-6)
        tt = np.r_[0.0, np.cumsum(dt)]
        # bounded jerk: box filter of the speed over time (area kept; v0 continued before t=0, 0 after the end)
        tq = np.arange(0.0, tt[-1] + _RT_DT, _RT_DT)
        vq = np.interp(tq, tt, v)
        nw = max(1, int(round(RT_JW / _RT_DT)))
        if nw > 1:
            vp = np.r_[np.full(nw, v[0]), vq, np.zeros(nw)]
            vs = np.convolve(vp, np.ones(nw) / nw, mode="same")[nw:]
            tq = np.arange(len(vs)) * _RT_DT
        else:
            vs = vq
        lam = np.r_[0.0, np.cumsum(0.5 * (vs[1:] + vs[:-1]) * _RT_DT)]
        lam *= ls[-1] / max(lam[-1], 1e-9)
        lam = np.maximum.accumulate(lam)
        self.tq, self.lam, self.T = tq, lam, float(tq[-1])
        i = len(vs) - 1  # braking start = the last local speed maximum
        while i > 0 and vs[i - 1] >= vs[i] - 1e-9:
            i -= 1
        self.brake = float(tq[i])
        # segment boundaries (time) of the path pieces, grip events
        self.bounds = []
        for k in range(len(ch)):
            idx = np.flatnonzero(labu == k)
            if len(idx):
                self.bounds.append((k, float(np.interp(ls[idx[0]], lam, tq))))
        self.events = []
        for k, nm, T, fn, pos in events:
            if pos >= len(Ys):
                te = self.T
            else:
                kk = [b for b in self.bounds if b[0] > k]
                te = kk[0][1] if kk else self.T
            self.events.append((te, T, fn, nm, k))

    def at(self, t):
        lam = float(np.interp(t, self.tq, self.lam))
        i = int(np.clip(np.searchsorted(self.ls, lam) - 1, 0, len(self.ls) - 2))
        f = (lam - self.ls[i]) / max(self.ls[i + 1] - self.ls[i], 1e-12)
        f = min(max(f, 0.0), 1.0)
        y = self.Y[i] * (1 - f) + self.Y[i + 1] * f
        g = self.G[i] * (1 - f) + self.G[i + 1] * f
        for te, T, fn, _, _ in self.events:
            if te <= t <= te + T:
                g = float(fn(min(1.0, (t - te) / T))[6])
            elif t > te + T and te >= self.T - 1e-9:
                g = float(fn(1.0)[6])
        return np.r_[y / W6, g]

    def segs(self, ch, flow0):
        out = []
        b = self.bounds
        for j, (k, ts) in enumerate(b):
            te = b[j + 1][1] if j + 1 < len(b) else self.T
            nm, T0, fn0 = ch[k]
            vc, ac = self.caps[k]
            T = max(te - ts, 1e-3)
            fn = _tag(lambda s, ts=ts, T=T: self.at(ts + s * T), vc, ac, flow=(j > 0 or flow0))
            out.append((nm, T, fn))
        for te, T, fn0, nm, k in self.events:  # an event at the very end: its own tail piece (arm at rest)
            if te >= self.T - 1e-9:
                vc, ac = _seg_caps(fn0, T)
                out.append((nm, T, _tag(lambda s, te=te, T=T: self.at(te + s * T), vc, ac, flow=True)))
        return out


def retime(pl, v0=0.0):
    """Whole-chain time-optimal-style retiming (Pham & Pham 2018 TOPP-RA idea, as in MODAP): every run of blendable
    free-motion segments becomes ONE path (corners rounded by RT_SIG) with a forward/backward speed profile under
    each segment's original peak speed / acceleration, the joint / slide limits and the curvature limit - it cruises
    through the junctions instead of stopping at each. Grasp / release / gated segments keep their stops. v0: the
    speed (W6 path units/s) the first run starts with (splicing onto a moving arm)."""
    if pl is None or not pl.segs:
        return pl
    segs = pl.segs
    out = P.Plan()
    i = 0
    brake = None
    while i < len(segs):
        j = i
        while j + 1 < len(segs) and _blendable(segs[j], segs[j + 1]):
            j += 1
        ch = segs[i:j + 1]
        first = i == 0 and v0 > 0
        gentle = _GENTLE["on"] and any(c[2](0.5)[6] < 0 or c[2](1.0)[6] < 0 for c in ch)
        if (j > i or first) and not gentle and not any(c[0] in ("wait", "hold", "hook_wait") for c in ch):
            try:
                run = _RTRun(ch, v0 if first else 0.0)
            except Exception:  # noqa: BLE001
                run = None
            if run is not None and run.ok:
                t_start = out.T if out.segs else 0.0
                out.segs += run.segs(ch, first)
                brake = t_start + run.brake
                STATS["retime"] = STATS.get("retime", 0) + 1
                i = j + 1
                continue
        out.segs += list(ch)
        brake = None
        i = j + 1
    out._brake = brake if brake is not None else out.T - EARLY
    return out


def _prio(arm):
    return 0 if is_master(arm) else 1


def _blocked(arm, t, why):
    STATS["blocked"] += 1
    if getattr(arm, "_blk0", None) is None:
        arm._blk0 = t
    arm._blk_why = why


def _unblocked(arm):
    arm._blk0 = None


def _deadlock(arm, t):
    """The MASTER is blocked > BLK by the slave's pose: the slave retreats (lifts its vessel to the fly height and
    re-plans its carry, or goes home and re-plans its pick); a blocked slave just waits for the master."""
    o = _other(arm)
    if o is None or arm._blk0 is None or t - arm._blk0 < BLK or not is_master(arm):
        return False
    if o.plan is not None and o.plan.segs and o.plan.segs[0][0] == "retreat" and t - o.t0 < o.plan.T:
        return False
    STATS["retreat"] += 1
    x = o.ep.arm_x(o.s)
    tip, R = o.kin.fk(x)
    pl = P.Plan()
    hv = _held_geom(o)
    g_cmd = o.plan.at(t - o.t0)[1][6] if o.plan is not None else P.GRIP_OPEN
    if o.stage == "place" and g_cmd < 0:  # still holding at the basket (aim / lower): lift straight up WITH the
        # vessel and re-aim afterwards (the generic retreat opened the gripper here and dropped it - 11/25 rt1 ep 3)
        top = np.r_[tip[:2], tip[2] + 0.06]
        T, fn, _ = P.cart_seg(o.kin, x, tip, top, R, P.GRIP_CLOSED)
        pl.add("retreat", T, fn)
        o.stage = "carry"  # -> arrive: re-aim + lower from up there
    elif hv is not None and o.stage in ("carry", "wait_row"):
        top = np.r_[tip[:2], max(max(FLY_Z) if FLY_Z else 0.0, tip[2] + 0.06)]
        T, fn, _ = P.cart_seg(o.kin, x, tip, top, R, P.GRIP_CLOSED)
        pl.add("retreat", T, fn)
        o.stage = "wait_row"  # re-plan the carry from up there
    else:
        T, fn = P.joint_seg(np.r_[x, P.GRIP_OPEN], np.r_[tuck_x(), x[5], P.GRIP_OPEN])
        pl.add("retreat", T, fn)
        if o.stage == "pick":
            o.stage = "idle"  # re-plan the pick after the retreat
        elif o.stage in ("home_wait",):
            o.stage = "home"
    o.plan, o.t0 = pl, t
    o._ccache = None
    arm._blk0 = None
    return False  # the master itself still holds this step


# ------------------------------------------------------------------ plan chaining (no stop between plans)
EARLY = float(os.environ.get("MJ_EARLY", 0.3))  # s before a plan ends the next one is decided and spliced on
DIRECT = os.environ.get("MJ_DIRECT", "1") == "1"  # after a place with another task left: straight to its pick


class _Predicted:
    """Plan the next step as if this arm were already at the end of its plan: arm_x / pan_xy (and the held vessel,
    carried rigidly with the gripper) are patched on the episode for the duration of the call."""

    def __init__(self, arm, x_end, held):
        self.arm, self.x_end, self.held = arm, np.asarray(x_end, float), held

    def __enter__(self):
        arm, ep = self.arm, self.arm.ep
        s = arm.s
        self.saved = {k: ep.__dict__.get(k) for k in ("arm_x", "pan_xy", "vessel")}
        f_arm, f_pan, f_ves = ep.arm_x, ep.pan_xy, ep.vessel
        x_now = f_arm(s)
        xe = self.x_end[:6].copy()
        sg = 1.0 if s == "L" else -1.0
        dq = float(xe[5] - x_now[5])
        tip0, R0 = arm.kin.fk(x_now)
        tip1, R1 = arm.kin.fk(xe)
        hi = arm.tasks[arm.k][0] if (self.held and arm.k < len(arm.tasks)) else None
        ep.arm_x = lambda s_, f=f_arm: xe.copy() if s_ == s else f(s_)
        ep.pan_xy = lambda s_, f=f_pan: (f(s_) + np.array([0.0, sg * dq])) if s_ == s else f(s_)

        def ves(i, f=f_ves):
            c, q = f(i)
            if hi is None or i != hi:
                return c, q
            Rv = np.zeros(9)
            mujoco.mju_quat2Mat(Rv, q)
            Rn = R1 @ R0.T @ Rv.reshape(3, 3)
            qn = np.zeros(4)
            mujoco.mju_mat2Quat(qn, Rn.reshape(-1))
            return tip1 + R1 @ (R0.T @ (np.asarray(c) - tip0)), qn
        ep.vessel = ves
        return self

    def __exit__(self, *a):
        ep = self.arm.ep
        for k, v in self.saved.items():
            if v is None:
                ep.__dict__.pop(k, None)
            else:
                ep.__dict__[k] = v
        return False


def _seg_index(pl, tau):
    t0 = 0.0
    for k, (_, T, _) in enumerate(pl.segs):
        if tau <= t0 + T:
            return k, t0
        t0 += T
    return len(pl.segs) - 1, t0 - pl.segs[-1][1]


def _junction(a, b, ov):
    """Superpose the last piece a (ends at rest) and the first piece b (starts at rest) overlapping by ov s."""
    Ta, Tb = a[1], b[1]
    a0, b0 = a[2](0.0), b[2](0.0)

    def X(tt):
        return a0 + (a[2](min(1.0, max(0.0, tt / Ta))) - a0) + (b[2](min(1.0, max(0.0, (tt - (Ta - ov)) / Tb))) - b0)
    cut = Ta - 0.5 * ov
    tot = Ta - ov + Tb
    return [(a[0], cut, lambda s_, X=X, c=cut: X(s_ * c)), (b[0], tot - cut, lambda s_, X=X, c=cut, d=tot - cut: X(c + s_ * d))]


def _early(arm, t, inner):
    """EARLY s before the current plan ends, decide the next stage now (as if at the end: _Predicted) and splice the
    new plan on with the junction blended, so the arm does not stop between pick -> carry -> place -> next."""
    pl = arm.plan
    if pl is None or getattr(arm, "_early_of", None) is pl:
        return False
    tau = t - arm.t0
    rem = pl.T - tau
    if RETIME:  # decide when the final braking starts (not EARLY s before the end: the arm would already be slowing)
        br = getattr(pl, "_brake", pl.T - EARLY)
        if tau < min(br, pl.T - EARLY) - 0.05 or rem <= 1.0 / 30.0:
            return False
    elif rem > EARLY or rem <= 1.0 / 30.0:
        return False
    st, last = arm.stage, pl.segs[-1][0]
    if st == "carry" and last in ("carry", "fly_down", "retract", "raise"):
        held = True
    elif st == "place" and last in ("open2", "up"):
        held = False
    elif st == "pick" and last == "lift":
        i, _ = arm.tasks[arm.k]
        c, _ = arm.ep.vessel(i)
        if not (c[2] > arm.z_pick + 0.012 and arm._held(i)):  # honest: the grasp must already hold
            return False
        held = True
    else:
        return False
    arm._early_of = pl
    t0_old, k_cur = arm.t0, _seg_index(pl, tau)[0]
    t_skip = sum(sg[1] for sg in pl.segs[:k_cur])
    t_end = t0_old + pl.T + 1e-6  # (+eps: t_end - t0 < T by rounding left the old plan 'running' -> no splice)
    with _Predicted(arm, pl.at(pl.T)[1], held):
        inner(arm, t_end)
    new = arm.plan
    if new is pl or new is None:
        arm.plan, arm.t0 = pl, t0_old
        return False
    if RETIME and _splice_rt(arm, t, pl, tau, new):
        return True
    old = list(pl.segs[k_cur:])
    segs = old + list(new.segs)
    j = len(old) - 1
    if _blendable(segs[j], segs[j + 1]):
        ov = min(BLEND, 0.45 * segs[j][1], 0.45 * segs[j + 1][1], rem - 1.0 / 30.0)
        if ov > 0.02:
            segs[j:j + 2] = _junction(segs[j], segs[j + 1], ov)
            STATS["chain"] = STATS.get("chain", 0) + 1
    comb = P.Plan()
    comb.segs = segs
    arm.plan, arm.t0 = comb, t0_old + t_skip
    arm._early_of = comb
    if hasattr(arm, "_gate_plan"):  # Isaac: the already running pieces passed their gates
        arm._gate_plan, arm._gate_done, arm._gate_wait = comb, set(range(len(old))), 0.0
    arm._apply(t)
    return True


def _splice_rt(arm, t, pl, tau, new):
    """Retimed splice: (rest of the running piece + the old plan's remaining pieces + the new plan) re-timed from the
    current command and speed as one path, then checked against the partner (no extra wait allowed)."""
    k_cur, t_seg0 = _seg_index(pl, tau)
    nm, T, fn = pl.segs[k_cur]
    s0 = min(max((tau - t_seg0) / T, 0.0), 0.999)
    vc, ac = _seg_caps(fn, T)
    part = (nm, T * (1 - s0), _tag(lambda s, fn=fn, s0=s0: fn(s0 + s * (1 - s0)), vc, ac, True))
    h = 0.01
    y0 = pl.at(tau)[1][:6] * W6
    y1 = pl.at(min(tau + h, pl.T))[1][:6] * W6
    v0 = float(np.linalg.norm(y1 - y0)) / h * getattr(arm, "_srate", 1.0)
    segs = [part] + list(pl.segs[k_cur + 1:]) + [s for s in new.segs]
    q = P.Plan()
    q.segs = segs
    comb = retime(q, v0=max(v0, 1e-3))
    stage = arm.stage
    dls = (0.0,) + (tuple(d for d in DELAYS if 0 < d <= WARP_SPLICE) if WARP else ())
    ok, _ = choose(arm, t, [comb], stage if stage != "home_wait" else "park", delays=dls, warp_only=True)
    if ok is None:
        STATS["rt_rej"] = STATS.get("rt_rej", 0) + 1
        return False
    comb = ok
    arm.plan, arm.t0 = comb, t
    arm._early_of = None  # the spliced plan may splice again at ITS end (pick -> carry -> place -> next)
    if hasattr(arm, "_gate_plan"):
        arm._gate_plan, arm._gate_done, arm._gate_wait = comb, {0}, 0.0
    STATS["chain"] = STATS.get("chain", 0) + 1
    arm._apply(t)
    return True


SH_REWARP = os.environ.get("MJ_SH_REWARP", "1") == "1"


def _rewarp(arm, t):
    """Shield veto on the slave: instead of freezing, re-time the rest of its plan from the current speed and slow it
    down along the same path (warp) until it clears the master's chain; False if no such slow-down exists."""
    pl = arm.plan
    tau = t - arm.t0
    if pl is None or tau >= pl.T - 0.05:
        return False
    k_cur, t_seg0 = _seg_index(pl, tau)
    nm, T, fn = pl.segs[k_cur]
    if nm in ("wait", "hold", "hook_wait", "retreat"):
        return False
    s0 = min(max((tau - t_seg0) / T, 0.0), 0.999)
    vc, ac = _seg_caps(fn, T)
    part = (nm, T * (1 - s0), _tag(lambda s, fn=fn, s0=s0: fn(s0 + s * (1 - s0)), vc, ac, True))
    h = 0.01
    y0 = pl.at(tau)[1][:6] * W6
    y1 = pl.at(min(tau + h, pl.T))[1][:6] * W6
    v0 = float(np.linalg.norm(y1 - y0)) / h * getattr(arm, "_srate", 1.0)
    q = P.Plan()
    q.segs = [part] + list(pl.segs[k_cur + 1:])
    comb = retime(q, v0=max(v0, 1e-3)) if RETIME else q
    dls = tuple(d for d in DELAYS if d > 0)
    stage = arm.stage
    ok, info = choose(arm, t, [comb], stage if stage != "home_wait" else "park", delays=dls, warp_only=True)
    if ok is None or not info.get("warp"):
        STATS["rw_rej"] = STATS.get("rw_rej", 0) + 1
        return False
    arm.plan, arm.t0 = ok, t
    if getattr(arm, "_early_of", None) is pl:
        arm._early_of = None
    if hasattr(arm, "_gate_plan"):
        arm._gate_plan, arm._gate_done, arm._gate_wait = ok, {0}, 0.0
    STATS["rewarp"] = STATS.get("rewarp", 0) + 1
    return True


# ------------------------------------------------------------------ ArmRunner hook
def install(R):
    global HOME_X
    HOME_X = R.HOME
    orig = R.ArmRunner.step

    def step(self, t):
        _GENTLE["on"] = False
        if RETIME and RT_TILT > 0 and self.k < len(self.tasks) and self.stage in ("pick", "carry", "wait_row", "place"):
            _, q = self.ep.vessel(self.tasks[self.k][0])
            Rv = np.zeros(9)
            mujoco.mju_quat2Mat(Rv, np.asarray(q, float))
            _GENTLE["on"] = math.degrees(math.acos(float(np.clip(Rv[8], -1.0, 1.0)))) > RT_TILT
            if _GENTLE["on"]:
                STATS["gentle"] = STATS.get("gentle", 0) + 1
        shield(self, t, R.CTRL_DT)
        if EARLY > 0 and _early(self, t, _inner):
            return
        _inner(self, t)

    def _inner(self, t):
        plan0, stage0 = self.plan, self.stage
        if stage0 == "home_wait" and (plan0 is None or t - self.t0 >= plan0.T):
            self._plan_park(t)
            self.plan = blend(self.plan)
            self.stage = "home"
            o = _other(self)
            if o is not None and not o.done:
                self.plan = _tuck_plan(self)
            pl, _ = choose(self, t, [self.plan], "park", improve=True)
            if pl is None:
                self.stage = "home_wait"
                _blocked(self, t, "home")
                if not _deadlock(self, t):
                    _hold(self, t, P.GRIP_OPEN)
            else:
                self.plan, self.t0 = pl, t
                self._commit_t = t
                _unblocked(self)
            return
        ac = getattr(self, "_acache", None)
        if (stage0 == "carry" and ac is not None and ac[0] == self.k and (plan0 is None or t - self.t0 >= plan0.T)
                and np.abs(ac[1] - self.ep.arm_x(self.s)).max() < 2e-3):  # blocked arrive, still at the same pose:
            # reuse the place plan (its IK took seconds per retry -> a 20-min episode, 11/25 f1 ep 54)
            self.plan, self.t0, self.stage = ac[2], t, "place"
        else:
            orig(self, t)
            if self.plan is plan0 or self.plan is None:
                return
            self.plan = blend(self.plan)
        new, st = self.plan, self.stage
        names = [s[0] for s in new.segs]
        grip_now = plan0.at(plan0.T)[1][6] if plan0 is not None else P.GRIP_OPEN
        if stage0 in ("idle",) and st == "pick":  # start a task
            pl, _ = choose(self, t, [new], "pick")
            if pl is None:
                self.stage = "idle"
                _blocked(self, t, "pick")
                if not _deadlock(self, t):
                    _hold(self, t, P.GRIP_OPEN)
                return
        elif stage0 in ("pick", "wait_row") and st == "carry":  # the carry: nominal + fly-over variants
            xk = self.ep.arm_x(self.s)
            cc = getattr(self, "_ccache", None)
            if cc is not None and cc[0] == self.k and np.abs(cc[1] - xk).max() < 2e-3:
                cands = cc[2]  # still at the same staging pose: reuse the candidates (IK is the expensive part)
            else:
                cands = [new]
                for fz in FLY_Z:
                    self.fly_z = fz
                    try:
                        self._plan_place(t)
                    finally:
                        self.fly_z = None
                    fp = blend(self.plan)
                    if fp is not new and self.stage == "carry" and "fly_down" in [s[0] for s in fp.segs]:
                        if _fly_ok(self, fp, fz):
                            cands.append(fp)
                self._ccache = (self.k, xk, cands)
            self.stage = "carry"
            pl, info = choose(self, t, cands, "carry")
            if pl is None:
                self.stage = "wait_row"
                _blocked(self, t, "carry")
                if not _deadlock(self, t):
                    _hold(self, t, P.GRIP_CLOSED)
                return
            if info["k"] > 0:
                STATS["fly"] += 1
        elif stage0 == "carry" and st == "place":  # arrive: align / lower / open over the place
            self._acache = (self.k, self.ep.arm_x(self.s), new)
            pl, _ = choose(self, t, [new], "place")
            if pl is None:
                self.stage = "carry"
                _blocked(self, t, "arrive")
                if not _deadlock(self, t):
                    _hold(self, t, grip_now)
                return
        elif stage0 == "place" and st == "home":  # leave the basket row (to the tucked waiting pose)
            o = _other(self)
            if o is not None and not o.done:
                new = _tuck_plan(self)
            if DIRECT and self.k < len(self.tasks):  # next task: go straight to its pick (no stop at home)
                park_plan = new
                self.stage = "idle"
                self._plan_pick(t)
                pick = blend(self.plan)
                pl, _ = choose(self, t, [pick], "pick")
                if pl is not None:
                    STATS["direct"] = STATS.get("direct", 0) + 1
                    self.plan, self.t0, self._commit_t = pl, t, t
                    _unblocked(self)
                    return
                self.stage = "home"
                self.plan, new = park_plan, park_plan
            pl, _ = choose(self, t, [new], "park", improve=True)
            if pl is None:
                self.stage = "home_wait"
                _blocked(self, t, "home")
                if not _deadlock(self, t):
                    _hold(self, t, P.GRIP_OPEN)
                return
        elif stage0 == "idle" and st == "park":
            o = _other(self)
            if o is not None and not o.done:
                new = _tuck_plan(self)
            pl, _ = choose(self, t, [new], "park")
            if pl is None:
                self.stage = "idle"
                _blocked(self, t, "park")
                if not _deadlock(self, t):
                    _hold(self, t, P.GRIP_OPEN)
                return
        elif st == "idle" and "prep" in names:
            pl, _ = choose(self, t, [new], "idle")
            if pl is None:
                self.prepped = None
                _hold(self, t, P.GRIP_OPEN)
                return
        else:
            return
        if pl is not new:
            STATS["delay"] += 1
        self.plan, self.t0 = pl, t
        self._commit_t = t
        _unblocked(self)

    R.ArmRunner.step = step
    R.ArmRunner._coord_inner = _inner


def _fly_ok(arm, pl, fz):
    """The fly-over variant really reaches its height (IK can fall short near the reach limit)."""
    t_c = 0.0
    for name, T, fn in pl.segs:
        if name == "carry":
            x = fn(0.5)
            tip, _ = arm.kin.fk(x[:6])
            return tip[2] > fz - 0.02
        t_c += T
    return False
