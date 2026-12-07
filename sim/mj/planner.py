"""Exact-state pick / slide / place planner for the bimanual task (MuJoCo first, then ported to Isaac), 11/22.

Design (user 11/22: "in sim you know where everything is: no hesitating above the object, right-side objects belong to
the right arm, never spawn on the rail, smooth motion"):
* Kinematics: full 6D pose IK (fixed-jaw tip position + gripper orientation) over the 5 arm joints AND the slide, by
  bounded least squares on the true model (warm starts + several seeds). The slide is a free IK variable with a soft
  pull toward a comfortable carriage position, so the arm is never asked for an awkward reach.
* Grasp: rim pinch, fixed jaw inside the wall on the rim side facing the arm's pan axis, moving jaw outside, jaws
  pointing straight down, closing axis radial (outward). Depth / inset per vessel type.
* Motion: time-parameterised joint-space trajectories (minimum-jerk quintic between key poses, durations from joint /
  slide speed limits), straight-line Cartesian descent / lift / lower as densely IK-solved joint paths. Phases advance
  on the clock, never on "error small enough": nothing hesitates. Grasp / place success is checked from the true state
  after the lift / release, with a bounded number of retries.
* Arms: an arm only takes vessels on its own side (x vs the midpoint of the pan axes); the basket row is a shared zone
  with a mutex (one arm placing at a time; the other waits at a pre-place point on its own side).
"""

import math

import mujoco
import numpy as np
from scipy.optimize import least_squares

from . import scene as S

if S.FINRAY or S.PRB:  # Fin-Ray blades (sim/mj/scene.py MJ_FINRAY): fixed blade tip centroid / its contact face 1.2 mm ahead
    FIX_TIP = np.array([-0.0145, 0.0004, -0.1009])
    FIX_HALF = 0.002
else:  # stock fixed finger
    FIX_TIP = np.array([-0.0106, -0.0003, -0.1014])  # fixed jaw tip centroid, gripper frame (jaws point along -z_g)
    FIX_HALF = 0.0035  # half the fixed jaw thickness along the closing axis (+x_g)
GRIP_OPEN, GRIP_CLOSED = 0.40, (-0.35 if S.PRB else -0.17)  # PRB: fully closed (user: the soft gripper is always closed all the way; blades meet at about -0.30)
import os as _os

# fixed tip depth under the rim. User 11/22: the Fin-Ray must NOT plunge to the bottom; with the soft (PRB) blades the
# rim sits in the blade's middle (shallow pinch, the blade wraps it) and the fixed blade only touches the wall
_PRB_DEF = S.PRB
PINCH = (float(_os.environ.get("MJ_PINCH_CUP", 0.012 if _PRB_DEF else 0.024)),
         float(_os.environ.get("MJ_PINCH_BOWL", 0.014 if _PRB_DEF else 0.018)))
BLADE_HALF_W = float(_os.environ.get("MJ_BLADE_HALF_W", 0.0139))  # fixed Fin-Ray blade half width (pad extent)
BLADE_BELOW = float(_os.environ.get("MJ_BLADE_BELOW", 0.009))  # blade pads reach this far below FIX_TIP
INSET = float(_os.environ.get("MJ_INSET", 0.0015 if _PRB_DEF else 0.009))
CAM_UP = math.radians(float(_os.environ.get("MJ_CAM_UP", 30.0)))  # gripper lean that raises the camera side (cups)
CAM_UP_BOWL = math.radians(float(_os.environ.get("MJ_CAM_UP_BOWL", _os.environ.get("MJ_CAM_UP", 30.0))))  # bowls: the
# flared outer wall lets the leaned moving jaw lever the bowl up, so they may use a smaller lean
WALL_TILT = float(_os.environ.get("MJ_WALL_TILT", 0.5))  # fraction of the wall taper the jaws are tilted by  # fixed jaw face this far inside the inner wall before closing


def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def rot_err(Ra, Rb):
    """Axis-angle vector of Ra^T Rb (rotation from a to b, in a's frame)."""
    R = Ra.T @ Rb
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


IK_JAC = _os.environ.get("MJ_IK_JAC", "1") == "1"  # 0 = the original finite-difference Jacobian


IK_LM = _os.environ.get("MJ_IK_LM", "0") == "1"  # 1 = small projected Levenberg-Marquardt instead of scipy trf


class _R:
    __slots__ = ("x",)


def _lm(fun, jac, x, lo, hi, iters=200, xtol=1e-7, ftol=1e-8):
    """Box-projected Levenberg-Marquardt (same xtol / ftol meaning as scipy). Returns an object with .x."""
    x = np.array(x, float)
    r = fun(x)
    c = r @ r
    J = jac(x)
    lam = 1e-3
    for _ in range(iters):
        A = J.T @ J
        g = J.T @ r
        # bound-active joints pushing outward are frozen for this step
        free = ~(((x <= lo + 1e-9) & (g > 0)) | ((x >= hi - 1e-9) & (g < 0)))
        D = np.maximum(np.diag(A), 1e-6)
        step = False
        while lam < 1e12:
            dx = np.zeros_like(x)
            Af = A[np.ix_(free, free)] + lam * np.diag(D[free])
            dx[free] = -np.linalg.solve(Af, g[free])
            xn = np.minimum(np.maximum(x + dx, lo), hi)
            rn = fun(xn)
            cn = rn @ rn
            if cn < c:
                step = True
                break
            lam *= 8.0
        if not step:
            break
        dxa = xn - x
        dc = c - cn
        x, r, c = xn, rn, cn
        lam = max(lam * 0.25, 1e-9)
        if dc <= ftol * max(c + dc, 1e-30) or np.linalg.norm(dxa) <= xtol * (xtol + np.linalg.norm(x)):
            break
        J = jac(x)
    o = _R()
    o.x = x
    return o


def _jl_inv(v):
    """Inverse left Jacobian of SO(3) at axis-angle v: d log(exp(d) E) = _jl_inv(log E) d."""
    th = float(np.linalg.norm(v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if th < 1e-6:
        return np.eye(3) - 0.5 * K
    if th > math.pi - 1e-3:
        th = math.pi - 1e-3
    c = 1.0 / th ** 2 - (1 + math.cos(th)) / (2 * th * math.sin(th))
    return np.eye(3) - 0.5 * K + c * (K @ K)


ROLL_CENTER = float(_os.environ.get("MJ_ROLL_CENTER", -0.78))  # rest-pose wrist roll (camera up, MuJoCo convention)
ROLL_HALF = float(_os.environ.get("MJ_ROLL_HALF", 1.5))


class Kin:
    """FK / IK of one arm (+ its slide) on a scratch copy of the model data."""

    def __init__(self, m, ids, side):
        self.m, self.ids, self.s = m, ids, side
        self.d = mujoco.MjData(m)
        self.qa = ids.qadr[side]
        self.qs = ids.slide_q[side]
        self.lo = np.r_[ids.jrange[side][:, 0], -S.SLIDE_MAX]
        self.hi = np.r_[ids.jrange[side][:, 1], S.SLIDE_MAX]
        self.lo[:5] += 0.03  # stay a little inside the joint limits (wrist roll too: rack releases sat on its stop)
        self.hi[:5] -= 0.03
        # user 11/22: the wrist camera must ALWAYS be on top. The roll solutions ~pi away from the rest roll are the
        # flipped (camera underneath / behind) family: keep the roll within ROLL_HALF of the rest roll
        self.lo[4] = max(self.lo[4], ROLL_CENTER - ROLL_HALF)
        self.hi[4] = min(self.hi[4], ROLL_CENTER + ROLL_HALF)

    def _clear_sets(self):
        m, s_ = self.m, self.s
        bn = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        self.pads = [g for g in range(m.ngeom) if bn(g).startswith(f"{s_}_") and "_seg" in bn(g) and m.geom_contype[g]]
        # user 11/23: the wrist camera mount hit things - it is checked too (collision mesh on the gripper body)
        self.mount = [g for g in range(m.ngeom) if bn(g) == f"{s_}_gripper" and m.geom_contype[g]
                      and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and "wrist_cam_mount" in m.mesh(m.geom_dataid[g]).name]
        self.obst = [g for g in range(m.ngeom) if (bn(g).startswith("basket") or bn(g) == "rack" or bn(g).endswith("stage")
                     or bn(g).endswith("carriage") or m.geom(g).name == "desk") and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.vgeoms = {}
        for g in range(m.ngeom):
            if bn(g).startswith("obj") and m.geom_contype[g]:
                self.vgeoms.setdefault(m.geom_bodyid[g], []).append(g)
        self.synced = False

    def sync(self, qpos):
        """Copy the episode state (vessel poses) into the scratch data so clearance sees the other vessels."""
        if len(qpos) == self.m.nq:
            self.d.qpos[:] = qpos
            self.synced = True

    def clearance(self, x, grip, target=None):
        """Min distance (m, <0 = overlap) at joints x / gripper angle grip of this arm's blade pads and wrist camera
        mount to the baskets, rack, desk and stages, and (once synced) to the other vessels; the mount also to the
        target vessel. The blades collide only with vessels in the physics (stability), so the planner keeps the
        open gripper off everything else (user 11/22: the open jaws hit the baskets / rack; 11/23: the mount hit)."""
        if not hasattr(self, "pads"):
            self._clear_sets()
        if not self.pads and not self.mount:
            return 1.0
        d = self.d
        d.qpos[self.qa] = x[:5]
        d.qpos[self.qs] = x[5]
        d.qpos[self.ids.grip_q[self.s]] = grip
        mujoco.mj_kinematics(self.m, d)
        tools = self.pads + self.mount
        c = d.geom_xpos[tools].mean(0)
        vess = []
        if self.synced:
            for b, gs in self.vgeoms.items():
                vess += [(g, b == target) for g in gs]
        best = 1.0
        for g2, is_t in [(g, False) for g in self.obst] + vess:
            if self.m.geom(g2).name != "desk" and np.linalg.norm(d.geom_xpos[g2] - c) > 0.25:
                continue
            for g1 in (self.mount if is_t else tools):  # pads touch the target vessel by design
                best = min(best, mujoco.mj_geomDistance(self.m, d, g1, g2, 0.02, None))
        return best

    def fk(self, x):
        """x = 5 arm joints + slide -> fixed tip position, gripper rotation."""
        d = self.d
        d.qpos[self.qa] = x[:5]
        d.qpos[self.qs] = x[5]
        mujoco.mj_kinematics(self.m, d)
        g = self.ids.gripper[self.s]
        R = d.xmat[g].reshape(3, 3).copy()
        return d.xpos[g] + R @ FIX_TIP, R

    def fkj(self, x):
        """fk plus the world Jacobians (3x6 position of the fixed tip, 3x6 angular) over the 5 joints + slide."""
        pt, Rt = self.fk(x)
        if not hasattr(self, "_jid"):
            m = self.m
            self._jid = np.array([int(np.flatnonzero(m.jnt_qposadr == a)[0]) for a in list(self.qa) + [self.qs]])
            self._hinge = np.array([m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self._jid], float)[:, None]
        a = self.d.xaxis[self._jid]  # 6x3 world axes
        r = pt - self.d.xanchor[self._jid]
        cr = np.c_[a[:, 1] * r[:, 2] - a[:, 2] * r[:, 1], a[:, 2] * r[:, 0] - a[:, 0] * r[:, 2],
                   a[:, 0] * r[:, 1] - a[:, 1] * r[:, 0]]
        h = self._hinge
        return pt, Rt, (h * cr + (1 - h) * a).T, (h * a).T

    def ik(self, p, R, x0, q_pref=None, w_rot=0.06, w_q=0.3, seeds=(), w_cont=0.0):
        """Pose IK. Returns (x, pos_err_m, rot_err_rad). w_cont > 0 pulls all joints toward x0 (path continuity)."""
        q_pref = x0[5] if q_pref is None else q_pref
        xref = np.array(x0, dtype=float)

        def res(x):
            pt, Rt = self.fk(x)
            r = np.r_[(pt - p) * 100.0, rot_err(Rt, R) * (w_rot * 100.0 / 6.0), (x[5] - q_pref) * w_q * 10]
            return np.r_[r, (x[:5] - xref[:5]) * w_cont] if w_cont else r

        jac = "2-point"
        if IK_JAC:  # analytic Jacobian (11/24): one FK per LM step instead of 7 finite-difference FKs
            ka = w_rot * 100.0 / 6.0
            nr = 12 if w_cont else 7

            def jac(x):
                pt, Rt, Jp, Jw = self.fkj(x)
                J = np.zeros((nr, 6))
                J[:3] = Jp * 100.0
                J[3:6] = -ka * (_jl_inv(rot_err(Rt, R)) @ (Rt.T @ Jw))
                J[6, 5] = w_q * 10
                if w_cont:
                    J[7:12, :5] = np.eye(5) * w_cont
                return J

        best = None
        for s0 in (x0,) + tuple(seeds):
            s0 = np.clip(s0, self.lo + 1e-6, self.hi - 1e-6)
            if IK_LM and IK_JAC:
                r = _lm(res, jac, s0, self.lo, self.hi)
            else:
                r = least_squares(res, s0, jac=jac, bounds=(self.lo, self.hi), xtol=1e-7, ftol=1e-8, max_nfev=400)
            pt, Rt = self.fk(r.x)
            e = (np.linalg.norm(pt - p), np.linalg.norm(rot_err(Rt, R)))
            if best is None or e[0] + 0.02 * e[1] < best[1] + 0.02 * best[2]:
                best = (r.x.copy(), e[0], e[1])
            if e[0] < 1e-3 and e[1] < 0.03:
                break
        return best


def grasp_frame(center, quat, typ, pan_xy, az=0.0, lean=None):
    """Fixed-tip target + gripper rotation for a rim pinch on the far rim (seen from the pan axis), turned by az."""
    g = S.GEO[typ]
    Rv = np.zeros(9)
    mujoco.mju_quat2Mat(Rv, quat)
    Rv = Rv.reshape(3, 3)
    up = Rv[:, 2]
    rim_c = center + up * g["rim"]
    to_arm = pan_xy - center[:2]
    # far rim (outward = away from the arm): the closing axis then points away from the arm and the wrist roll sits near
    # 0; the near rim needs a roll of about pi, outside the wrist's range (-2.74 .. 2.84)
    u = -np.r_[to_arm / max(np.linalg.norm(to_arm), 1e-6), 0.0]
    if az:  # rim point turned by az about the vessel axis (side rims: no extra reach, roll within range)
        c, s_ = math.cos(az), math.sin(az)
        u = np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1], 0.0])
    dp = PINCH[typ]
    r_wall = g["r_in"] - dp * math.tan(g["alpha"])  # inner wall radius at the grasp depth
    inset = INSET
    if S.PRB:  # the fixed Fin-Ray blade is ~28 mm wide (pads y_g -13..+14 mm) and reaches ~9 mm below FIX_TIP: on a
        # curved wall its edges sit deeper than its centre by the sagitta. Push it in by that (cups ~6 mm, bowls ~2.5 mm)
        # so the edges do not cut into / hook on the 2.5 mm wall (agent audit 11/22: 7/7 cup failures were this hook)
        r_lo = g["r_in"] - (dp + BLADE_BELOW) * math.tan(g["alpha"])
        inset = max(INSET, r_lo - math.sqrt(max(r_lo ** 2 - BLADE_HALF_W ** 2, 0.0)) + 0.001)
    p_face = rim_c + u * (r_wall - inset) - up * dp
    p_tip = p_face - u * FIX_HALF
    # jaws parallel to the wall (user 11/22: no clipping): tilted by the wall taper alpha, pointing down along the
    # wall toward the axis; the closing axis is the wall normal. Without the tilt the Fin-Ray blade inside a bowl
    # (taper 26.6 deg) pokes through the sloped wall below the pinch.
    a = g["alpha"] * WALL_TILT
    x_g = u * math.cos(a) - np.array([0.0, 0.0, 1.0]) * math.sin(a)  # closing axis: fixed (inside) -> moving (outside)
    z_g = u * math.sin(a) + np.array([0.0, 0.0, 1.0]) * math.cos(a)  # jaws point along -z_g
    y_g = np.cross(z_g, x_g)
    if lean is None:
        lean = CAM_UP_BOWL if typ == 1 else CAM_UP
    if lean:  # user 11/22: the wrist camera (+y_g side) must face UP. Lean the gripper about the closing axis so the
        # camera side rises by CAM_UP (the jaws then lean the other way, within the wall's tangent plane: the pinch,
        # the closing axis and the fixed tip target are unchanged)
        cb, sb = math.cos(lean), math.sin(lean)
        y_g, z_g = y_g * cb + z_g * sb, z_g * cb - y_g * sb
    return p_tip, np.stack((x_g, y_g, z_g), 1), u


class Plan:
    """A time-parameterised joint trajectory: list of (T, path) with path(s in [0,1]) -> 7-vector (5 arm, slide, grip)."""

    def __init__(self):
        self.segs = []  # (name, T, fn)

    def add(self, name, T, fn):
        self.segs.append((name, max(T, 1e-3), fn))

    @property
    def T(self):
        return sum(s[1] for s in self.segs)

    def at(self, t):
        for name, T, fn in self.segs:
            if t <= T:
                return name, fn(t / T)
            t -= T
        name, T, fn = self.segs[-1]
        return name, fn(1.0)


V_JOINT = 2.0  # rad/s peak (min-jerk peak = 1.875 x mean)
V_SLIDE = 0.09  # m/s peak (T8 x 8: 0.1)
V_CART = 0.09  # m/s peak for the straight lines


V_JOINT_HELD = 0.8  # rad/s peak while carrying a vessel (heavier randomized vessels: 12-30 g)


def joint_seg(a, b, t_min=0.4, held=False):
    """Minimum-jerk joint-space segment a -> b (7-vectors); duration from the speed limits."""
    dq = np.abs(b[:5] - a[:5]).max()
    ds = abs(b[5] - a[5])
    T = max(t_min, 1.875 * dq / (V_JOINT_HELD if held else V_JOINT), 1.875 * ds / V_SLIDE)
    return T, (lambda s: a + (b - a) * quintic(s))


def _knots(kin, x_start, targets, q_of):
    """IK knots along a list of (p, R), each warm-started from the previous one. A knot that jumps (another IK branch,
    > 0.25 rad on any joint) is re-solved from the previous knot with a stronger continuity pull."""
    xs = [x_start.copy()]
    x = x_start.copy()
    for k, (p, R) in enumerate(targets):
        xn, _, _ = kin.ik(p, R, x, q_pref=q_of(k + 1), w_q=30.0)
        if np.abs(xn[:5] - x[:5]).max() > 0.25:
            xn2, _, _ = kin.ik(p, R, x, q_pref=q_of(k + 1), w_q=30.0, w_cont=3.0)
            if np.abs(xn2[:5] - x[:5]).max() < np.abs(xn[:5] - x[:5]).max():
                xn = xn2
        x = xn
        xs.append(x.copy())
    if KNOT_CHECK["on"]:  # place moves (agent audit 11/22): the w_rot 0.06 knots could end ~20 deg off the planned
        # (vessel-upright) orientation, tilting the held vessel 0.1-0.4 rad on arrival; re-solve the end pose and blend
        p, R = targets[-1]
        _, Rk = kin.fk(xs[-1])
        er = np.linalg.norm(rot_err(Rk, R))
        if er > math.radians(3):
            xe, _, er2 = kin.ik(p, R, x_start, q_pref=q_of(len(targets)), w_q=30.0, w_rot=1.0,
                                seeds=(xs[-1], np.r_[x_start[:5] * 0, x_start[5]]))
            if er2 < er * 0.5:  # ramp the end correction onto the knots (keeps the curved carry; a straight
                # joint blend from the start threw the Bezier path away - agent audit 11/23)
                n = len(targets)
                dx = xe - xs[-1]
                xs = [xs[k] + dx * (k / n) ** 2 * (3 - 2 * k / n) for k in range(n + 1)]
    return np.array(xs)


KNOT_CHECK = {"on": False}  # set by run.ArmRunner._plan_place only (pick motions keep the plain knots)


def _timed(xs, grip, t_cart, held):
    """Quintic timing over the knots; the duration is at least the Cartesian time AND what the joints / slide need at
    their speed limits, so no segment asks the servos for more than they can do (nothing flashes past)."""
    dq = np.abs(np.diff(xs[:, :5], axis=0)).sum(0).max()
    ds = np.abs(np.diff(xs[:, 5])).sum()
    T = max(t_cart, 1.875 * dq / (V_JOINT_HELD if held else V_JOINT), 1.875 * ds / V_SLIDE)

    def fn(s, xs=xs, grip=grip):
        u = quintic(s) * (len(xs) - 1)
        i = min(int(u), len(xs) - 2)
        f = u - i
        return np.r_[xs[i] * (1 - f) + xs[i + 1] * f, grip]

    return T, fn


def cart_seg(kin, x_start, p0, p1, R, grip, n=12, t_min=0.4, held=None):
    """Straight line of the fixed tip p0 -> p1 at fixed orientation, slide fixed: IK knots, joint-limited quintic time."""
    held = grip < 0 if held is None else held
    tg = [(p0 + (p1 - p0) * k / n, R) for k in range(1, n + 1)]
    xs = _knots(kin, x_start, tg, lambda k: x_start[5])
    T, fn = _timed(xs, grip, max(t_min, 1.875 * np.linalg.norm(p1 - p0) / V_CART), held)
    return T, fn, xs[-1]


def slerp_R(R0, R1, s):
    v = rot_err(R0, R1)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / max(np.linalg.norm(v), 1e-9), np.linalg.norm(v) * s)
    Rd = np.zeros(9)
    mujoco.mju_quat2Mat(Rd, q)
    return R0 @ Rd.reshape(3, 3)


V_CARRY = float(_os.environ.get("MJ_V_CARRY", 0.18))  # carries took 4-24 s at 0.08 (joint / slide limits still cap it)


def carry_seg(kin, x_start, p0, p1, R0, R1, q1, grip, n=16, v=None, t_min=0.6, via=None):
    """Horizontal straight line of the fixed tip p0 -> p1 (same height), orientation R0 -> R1, slide moving linearly to
    q1 on the same clock: IK knots, joint/slide-limited quintic time. Never dips (joint-space interpolation between two
    high poses can sweep the held vessel through a basket wall)."""
    q0 = x_start[5]
    if via is None:
        pts = [p0 + (p1 - p0) * k / n for k in range(1, n + 1)]
        length = np.linalg.norm(p1 - p0)
    else:  # user 11/22: a natural curve, not the shortest line - quadratic Bezier through the control point `via`
        bz = lambda u: (1 - u) ** 2 * p0 + 2 * (1 - u) * u * via + u ** 2 * p1  # noqa: E731
        pts = [bz(k / n) for k in range(1, n + 1)]
        length = float(sum(np.linalg.norm(b - a) for a, b in zip([p0] + pts[:-1], pts)))
    tg = [(pts[k - 1], slerp_R(R0, R1, k / n)) for k in range(1, n + 1)]
    xs = _knots(kin, x_start, tg, lambda k: q0 + (q1 - q0) * k / n)
    v = V_CARRY if v is None else v
    T, fn = _timed(xs, grip, max(t_min, 1.875 * length / v), grip < 0)
    return T, fn, xs[-1]


AZ = tuple(round(k * 2 * math.pi / 18 - math.pi, 4) for k in range(18))  # azimuths tried (rad from the far rim)
CAM_W = float(_os.environ.get("MJ_CAM_W", 0.6))  # cost per degree of camera penalty (cam_angle)
CAM_UP_MIN = float(_os.environ.get("MJ_CAM_UP_MIN", 20.0))  # deg: the camera side must rise at least this much
CAM_ARM = float(_os.environ.get("MJ_CAM_ARM", 0.3))  # weight of the horizontal 'toward the arm' preference


CAM_AXIS = np.array([0.0, -0.634, -0.773])  # wrist camera optical axis in the gripper frame (finray.CAM_Z)


def cam_angle(R, to_arm):
    """Camera penalty in degrees. The wrist camera sits on the +y_g side of the gripper (finray.CAM_POS) looking
    down-in at the jaws (CAM_AXIS). User 11/22: it must face UP (never sideways into the neighbouring vessels or down at
    the table) and the LENS must look FORWARD, away from the arm, like the real working posture ("鏡頭又翻去後面了":
    flipped so the lens looked back at the arm). Penalty = degrees the mount side is below CAM_UP_MIN + CAM_ARM x the
    horizontal angle between the lens axis and the forward (away-from-arm) direction; a backward lens is rejected."""
    up = math.degrees(math.asin(np.clip(R[2, 1], -1, 1)))
    pen = max(0.0, CAM_UP_MIN - up)
    ax = (R @ CAM_AXIS)[:2]
    na, nt = np.linalg.norm(ax), np.linalg.norm(to_arm)
    if na > 1e-6 and nt > 1e-6:
        fwd_ang = math.degrees(math.acos(np.clip(-(ax @ to_arm) / (na * nt), -1, 1)))
        pen += CAM_ARM * fwd_ang + (200.0 if fwd_ang > 90.0 else 0.0)
    return pen


LEANS = tuple(math.radians(float(v)) for v in _os.environ.get("MJ_LEANS", "20,30,40,50").split(","))
"""Pick: gripper leans tried (camera side up). The SO-101 has 5 joints: only some leans are reachable at a given spot,
so the IK picks among them instead of forcing one (a forced lean left 20-70 deg rotation errors)."""
PICK_CANDS = tuple((a, l) for a in AZ for l in LEANS)


def best_pose(kin, make, x0, q_pref, seeds, to_arm=None, cands=AZ, clear=None, _strict=True):
    """Try the candidate azimuths: make(az) -> (tip, R, extra); IK each; keep the lowest cost (pos mm + 0.3 x rot deg
    + CAM_W x camera angle off the arm side). Returns (x, pos_err, rot_err, az, tip, R, extra)."""
    best = None
    for az in cands:
        tip, R, extra = make(az)
        cam = cam_angle(R, to_arm) if to_arm is not None else 0.0
        if _strict and to_arm is not None and cam > 100:  # clearly the wrong side: skip the IK
            continue
        x, ep, er = kin.ik(tip, R, x0, q_pref=q_pref, seeds=seeds, w_q=PREF_WQ)
        if to_arm is not None:  # judge the camera on the orientation the 5-joint arm REACHES, not the target (the
            # IK gave up rotation and the camera ended sideways / underneath while the target looked fine)
            Rk = kin.fk(x)[1]
            cam = cam_angle(Rk, to_arm)
            if _strict and (cam > 100 or math.degrees(math.asin(np.clip(Rk[2, 1], -1, 1))) < CAM_UP_MIN
                            or math.degrees(er) > ROT_MAX):  # an inexact pose puts the blades off the rim (misses)
                continue
        # user 11/22: slide over first, then reach FORWARD (no twisting sideways / back to a vessel beside the base)
        cost = ep * 1000 + 0.3 * math.degrees(er) + CAM_W * cam + PAN_W * abs(math.degrees(x[0]))
        if not _strict and to_arm is not None:  # fallback (agent audit 11/23): no +200 lens-backward cliff here - it
            # drove the wrist roll to its stop and swept the camera under / behind. Keep the camera UP and the roll
            # near where it is; the lens direction only weighs lightly
            Rk = kin.fk(x)[1]
            up = math.degrees(math.asin(np.clip(Rk[2, 1], -1, 1)))
            ax = (Rk @ CAM_AXIS)[:2]
            na, nt = np.linalg.norm(ax), np.linalg.norm(to_arm)
            lens = math.degrees(math.acos(np.clip(-(ax @ to_arm) / (na * nt), -1, 1))) if na > 1e-6 and nt > 1e-6 else 0
            cost = (ep * 1000 + 0.3 * math.degrees(er) + 2.0 * max(0.0, CAM_UP_MIN - up) + 0.1 * lens
                    + 15.0 * max(0.0, abs(x[4] - x0[4]) - 0.8) + PAN_W * abs(math.degrees(x[0])))
        if clear is not None and (best is None or cost < best[0]):
            cost += clear(x, tip, R, extra)
        if best is None or cost < best[0]:
            best = (cost, x, ep, er, az, tip, R, extra)
    if best is None:  # no candidate keeps the lens forward (e.g. some rack releases): take the least-bad one
        return best_pose(kin, make, x0, q_pref, seeds, to_arm, cands, clear, _strict=False)
    return best[1:]


ROT_MAX = float(_os.environ.get("MJ_ROT_MAX", 10.0))  # deg: reject candidates the 5-joint arm reaches this far off
PREF_WQ = float(_os.environ.get("MJ_PREF_WQ", 3.0))  # slide-preference weight in the candidate IK (was 0.3: ignored)
PAN_W = float(_os.environ.get("MJ_PAN_W", 0.1))  # cost per degree of shoulder pan (reach forward, not sideways)
CLR_MIN = float(_os.environ.get("MJ_CLR_MIN", 0.004))  # open blades must stay this far from baskets / rack / desk / stage
CLR_W = float(_os.environ.get("MJ_CLR_W", 8.0))  # cost per mm of missing clearance
