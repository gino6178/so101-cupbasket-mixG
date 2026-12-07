"""Scripted oracle V3 for BiTidy-CupBasket-SO101 with the T8 linear slides (``BITIDY_SCRIPT=oracle_cup_basket_v3:CupBasketScriptV3``).

Data-collection expert for the bimanual cup / bowl task (11/22). Each arm works on its command slot (left = slot 0,
right = slot 1), both at the same time. Compared with V2 (``oracle_cup_basket_v2``):

* SMOOTH MOTION. Every move is a planned Cartesian pad trajectory: a minimum-jerk (quintic) segment from where the pads
  are to a live goal, its duration set by per-phase peak velocity / acceleration limits, transit segments lifted over the
  obstacles on their path by a C2 bump (64 t^3 (1-t)^3). The trajectory is tracked with damped least squares on the TRUE
  root pose (``body_link_jacobian_w``): pad position is the primary task, the jaw pointing direction (approach) or the
  held vessel's re-uprighting (carry, V2's null-space servo) the secondary task in its null space, joint-limit
  avoidance a third. Feed-forward of the reference velocity, an integral term against PD sag near the goal, joint step
  clamp + low-pass. No snapping between phases (each phase starts from where the pads are), no fixed world waiting points.
* COORDINATED SLIDE (``BITIDY_CB_SLIDE=1``, track mode). Before each reach the carriage position q is chosen by a grid
  search (|q| <= SLIDE_MAX) for a comfortable reach: pan axis -> target distance in [R_LO, R_HI], within A_MAX of
  straight ahead, never closer than R_MIN (under the raised base), plus a style term. The carriage follows its own
  minimum-jerk profile (peak <= 0.9 x SLIDE_SPEED, so ``slide_step`` tracks it without bang-bang) on the SAME clock as the
  arm segment: slide and arm start and stop together (RISE: toward the vessel, CARRY: toward the place, PARK: optional
  home). The slide stands still during hover, descent, close, lift, lower, release and up.
* FULL FLOW with recovery. Rim pinch (fixed jaw inside the wall, deep pinch ``BITIDY_CB_PINCH_CUP/_BOWL``, taper), lift
  to a path-local carry height (vessel bottom CARRY_CLEAR over every vessel / basket / rack on the carry path), carry,
  lower steering the MEASURED vessel onto the zone / stack axis (``T.nest_target``) or the rack funnel
  (``BITIDY_CB_RACK``), open, straight up, park at a root-relative point. Regrasp when the lift does not take the vessel,
  open + retry when it is lost while carrying, retry when it ends anywhere but placed (``BITIDY_CB_RETRIES``). Arm
  collision: the row lock of V2 only where the two place points / reach segments come close.
* DATA VARIETY per episode and arm: speed scale, jaw tilt, wrist roll, hover height, slanted approach, arc height,
  pauses, slide style.

``arms[i].p`` keeps V2's phase ids (RISE..PARK, imported from ``oracle_cup_basket_v2``); an arm without a command
idles with p = RISE like V2. ``vla_record.py`` (vlarec) works unchanged.

Knobs (env vars; defaults in brackets):
  speed / limits   BITIDY_CB3_V_FREE [0.14] m/s, _A_FREE [0.5] m/s^2, _V_CARRY [0.09], _A_CARRY [0.22], _V_DOWN [0.045],
                   _V_LIFT [0.06], _V_LOWER [0.05], _V_UP [0.07], _T_MIN [0.35] s, _DQ_MAX [0.03] rad/step
  controller       _GAIN [0.8], _FF [0.8], _KI [0.04], _I_MAX [0.03], _SMOOTH [0.3] (joint step low-pass), _K_POINT [0.3],
                   _K_LIM [1.0], _UP_K [0.3] (carry re-uprighting, V2 NULL_K), _ACT [armik|lead]
  slide            _R_LO [0.16], _R_HI [0.26], _R_MIN [0.125], _A_MAX [0.785] rad, _SLIDE_V [0.9 x SLIDE_SPEED]
                   _STYLE [mix] = reach | lazy | straight | rand | mix (per episode: 50 % reach, 20 % each lazy / straight,
                   10 % rand), _PARK_HOME [0.5] probability that the carriage returns to q = 0 while parking
  variety          _SPEED [0.8,1.2] speed scale range, _TILT [0.5] jaw forward tilt, _TILT_J [0.15], _ROLL_J [0.25] rad,
                   _HOVER_J [0.3] (x HOVER), _APP_J [0.35] slanted approach, _ARC_J [0.03] m extra arc,
                   _PAUSE [0.15,0.6] probability, max s of a pause at a phase start (hover, carry, open, park)
  task             BITIDY_CB_RETRIES [1], BITIDY_CB3_CLR_D [0.15] / _CLR_SEG [0.08] (concurrent placing allowed above
                   these distances, else row lock), _CLOSE_STEPS [24], _OPEN_STEPS [12], _LOWER_DROP [75]
  shared with V2   BITIDY_CB_PINCH_CUP/_BOWL/_TAPER, _FIX_IN, _NEST_CLR, _CARRY_CLEAR, _REL_CUP/_REL_BOWL/_REL_EMPTY, _HOVER,
                   _UP, _IDLE_FWD/_IDLE_Z, _ZMAX
  logging          BITIDY_CB3_STATS [1]: one ``BITIDY_CB3_STATS`` line per finished batch, ALL episodes (joint, per arm,
                   final phase of failed slots, retries, success time, smoothness); BITIDY_CB3_DEBUG=1 traces env 0.
"""

from __future__ import annotations

import math
import os

import torch

from . import cup_basket_env_cfg as T
from . import env_cfg as base
from .oracle_cup_basket_v2 import CARRY, CLOSE, DOWN, HOVER_P, LIFT, LOWER, OPEN, PARK, RISE, UP, RimArm
from .scripted import ARM_SCALE, ArmIK, _skew

LAST = PARK
ARMS = ("robot_left", "robot_right")
DT = 1.0 / 30.0  # control step (decimation 4 x 1/120 s)
_NAMES = ("RISE", "HOVER", "DOWN", "CLOSE", "LIFT", "CARRY", "LOWER", "OPEN", "UP", "PARK")


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _pair(name: str, default: str) -> tuple[float, float]:
    a, b = (float(v) for v in os.environ.get(name, default).split(","))
    return a, b


def _col(v: torch.Tensor) -> torch.Tensor:
    return v.unsqueeze(-1)


def _mj(tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimum-jerk position s(tau) and ds/dtau, tau clamped to [0, 1]."""
    t = tau.clamp(0.0, 1.0)
    s = t * t * t * (10 - 15 * t + 6 * t * t)
    ds = 30 * t * t * (1 - t) * (1 - t)
    return s, ds


def _bump(tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """C2 arc profile 64 t^3 (1-t)^3 (peak 1 at 0.5, zero velocity / acceleration at both ends) and its derivative."""
    t = tau.clamp(0.0, 1.0)
    b = 64 * t ** 3 * (1 - t) ** 3
    db = 192 * t * t * (1 - t) * (1 - t) * (1 - 2 * t)
    return b, db


def _seg_dist(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Horizontal distance of points c (n, K, 2) to the segments a -> b (n, 2)."""
    ab = b - a
    l2 = (ab * ab).sum(-1, keepdim=True).clamp(min=1e-9)
    t = (((c - a.unsqueeze(1)) * ab.unsqueeze(1)).sum(-1) / l2).clamp(0.0, 1.0)
    proj = a.unsqueeze(1) + t.unsqueeze(-1) * ab.unsqueeze(1)
    return torch.linalg.vector_norm(c - proj, dim=-1)


def _seg_seg(a0, a1, b0, b1, k: int = 9) -> torch.Tensor:
    """Approximate min distance between 2-D segments a0-a1 and b0-b1 (n, 2): samples of one against the other."""
    s = torch.linspace(0, 1, k, device=a0.device).view(1, -1, 1)
    pa = a0.unsqueeze(1) + s * (a1 - a0).unsqueeze(1)
    pb = b0.unsqueeze(1) + s * (b1 - b0).unsqueeze(1)
    return torch.minimum(_seg_dist(b0, b1, pa).min(-1).values, _seg_dist(a0, a1, pb).min(-1).values)


class Arm3:
    """Planned smooth rim-pinch pick and place for one arm (all envs; acts where ``active``)."""

    # speeds (m/s, m/s^2) per phase family
    V_FREE = _f("BITIDY_CB3_V_FREE", 0.08)
    A_FREE = _f("BITIDY_CB3_A_FREE", 0.3)
    V_CARRY = _f("BITIDY_CB3_V_CARRY", 0.06)
    A_CARRY = _f("BITIDY_CB3_A_CARRY", 0.15)
    V_DOWN = _f("BITIDY_CB3_V_DOWN", 0.03)
    V_LIFT = _f("BITIDY_CB3_V_LIFT", 0.04)
    V_LOWER = _f("BITIDY_CB3_V_LOWER", 0.035)
    V_UP = _f("BITIDY_CB3_V_UP", 0.05)
    T_MIN = _f("BITIDY_CB3_T_MIN", 0.35)
    DQ_MAX = _f("BITIDY_CB3_DQ_MAX", 0.033)
    # controller
    GAIN = _f("BITIDY_CB3_GAIN", 0.8)
    FF = _f("BITIDY_CB3_FF", 0.8)
    KI = _f("BITIDY_CB3_KI", 0.0)
    I_MAX = _f("BITIDY_CB3_I_MAX", 0.03)
    SMOOTH = _f("BITIDY_CB3_SMOOTH", 0.3)
    K_POINT = _f("BITIDY_CB3_K_POINT", 0.3)
    K_LIM = _f("BITIDY_CB3_K_LIM", 1.0)
    DAMP = _f("BITIDY_CB3_DAMP", 6e-4)  # DLS damping of the pad task (m^2)
    SEC_MAX_CARRY = _f("BITIDY_CB3_SEC_MAX_CARRY", 0.006)
    SEC_MAX = _f("BITIDY_CB3_SEC_MAX", 0.01)
    DQ1_MAX = _f("BITIDY_CB3_DQ1_MAX", 0.06)  # rad/step: the pad task's joint step keeps its direction up to this
    KJ = _f("BITIDY_CB3_KJ", 0.08)  # joint-space integral gain (per step)
    JINT_MAX = _f("BITIDY_CB3_JINT_MAX", 0.03)  # rad/step cap of the null-space (pointing / upright / limit) motion
    SEC_MIN = _f("BITIDY_CB3_SEC_MIN", 0.004)  # rad/step always left for the pointing task on the approach
    TILT_FAR = _f("BITIDY_CB3_TILT_FAR", 0.6)  # extra forward jaw tilt for far places (more reach, vessel still upright)
    FAR_R = _pair("BITIDY_CB3_FAR_R", "0.27,0.33")  # place distance from the pan axis: no extra tilt .. full TILT_FAR
    REACH_BIAS = _pair("BITIDY_CB3_REACH_BIAS", "0.012,0.003")  # far places: aim this much nearer (zone, stack / rack)
    UP_K = _f("BITIDY_CB3_UP_K", 0.1)
    UP_MAX = _f("BITIDY_CB3_UP_MAX", 0.02)
    ACT = os.environ.get("BITIDY_CB3_ACT", "lead")
    WARP = _pair("BITIDY_CB3_WARP", "0.012,0.035")  # reference clock: full speed below / stopped above this tracking error (m)
    # slide
    R_LO = _f("BITIDY_CB3_R_LO", 0.16)
    R_HI = _f("BITIDY_CB3_R_HI", 0.26)
    R_MIN = _f("BITIDY_CB3_R_MIN", 0.125)
    A_MAX = _f("BITIDY_CB3_A_MAX", math.pi / 4)
    SLIDE_V = _f("BITIDY_CB3_SLIDE_V", 0.9 * T.SLIDE_SPEED)
    STYLE = os.environ.get("BITIDY_CB3_STYLE", "mix")
    PARK_HOME = _f("BITIDY_CB3_PARK_HOME", 0.5)
    # variety
    SPEED = _pair("BITIDY_CB3_SPEED", "0.8,1.2")
    TILT = _f("BITIDY_CB3_TILT", 0.5)
    TILT_J = _f("BITIDY_CB3_TILT_J", 0.15)
    ROLL_J = _f("BITIDY_CB3_ROLL_J", 0.25)
    HOVER = _f("BITIDY_CB_HOVER", 0.04)
    HOVER_J = _f("BITIDY_CB3_HOVER_J", 0.3)
    APP_J = _f("BITIDY_CB3_APP_J", 0.35)
    ARC_J = _f("BITIDY_CB3_ARC_J", 0.03)
    PAUSE = _pair("BITIDY_CB3_PAUSE", "0.15,0.6")
    # task geometry (shared with V2)
    PINCH_T = RimArm.PINCH_T
    PINCH_TAPER = RimArm.PINCH_TAPER
    NEST_CLR = RimArm.NEST_CLR
    FIX_IN = RimArm.FIX_IN
    CARRY_CLEAR = RimArm.CARRY_CLEAR
    ZMAX = RimArm.ZMAX
    REL_ABOVE = RimArm.REL_ABOVE
    REL_EMPTY = RimArm.REL_EMPTY
    UP_DZ = RimArm.UP_DZ
    TIP_CLEAR = _f("BITIDY_CB3_TIP_CLEAR", 0.03)
    CLOSE_STEPS = int(_f("BITIDY_CB3_CLOSE_STEPS", 24))
    OPEN_STEPS = int(_f("BITIDY_CB3_OPEN_STEPS", 12))
    LOWER_DROP = int(_f("BITIDY_CB3_LOWER_DROP", 75))
    HOVER_TOL = _f("BITIDY_CB3_HOVER_TOL", 0.008)
    GRASP_TOL = _f("BITIDY_CB3_GRASP_TOL", 0.004)
    CENTRE = _f("BITIDY_CB3_CENTRE", 0.003)
    OVER_OK = _f("BITIDY_CB3_OVER_OK", 0.007)
    LOST_STEPS = int(_f("BITIDY_CB3_LOST_STEPS", 10))
    HELD_D = _f("BITIDY_CB3_HELD_D", 0.032)  # pad within this of the rim circle = vessel between the jaws
    SETTLE = int(_f("BITIDY_CB3_SETTLE", 90))  # steps after the end of a segment before a phase is forced on

    def __init__(self, env, arm: str, index: int):
        self.env, self.arm, self.index = env, arm, index
        self.ik = ArmIK(env, arm)
        robot = self.ik.robot
        self.robot = robot
        self.cols4 = list(self.ik.jac_cols)
        self.j4 = list(self.ik.joints)
        self.j5 = self.j4 + [self.ik.roll]
        self.cols5 = self.cols4 + [self.ik.roll + robot.num_base_dofs]
        n, dev = env.num_envs, env.device
        self.n, self.dev = n, dev
        z = lambda *s: torch.zeros((n, *s), device=dev)  # noqa: E731
        self.p = torch.zeros(n, dtype=torch.long, device=dev)
        self.t = torch.zeros_like(self.p)  # steps since the phase / segment started
        self.prev_pc = torch.full_like(self.p, -1)
        self.x0 = z(3)
        self.seg_T = torch.ones(n, device=dev)  # segment duration (steps)
        self.arc_h = z()
        self.dwell = torch.zeros_like(self.p)
        self.q0 = z()
        self.q1 = z()
        self.q_move = torch.zeros(n, dtype=torch.bool, device=dev)
        self.u = z(2)
        self.u[:, 0] = 1.0
        self.gpad = z(3)
        self.off = z(3)
        self.off_f = z(3)
        self.release = z(3)
        self.carry_z = z()
        self.integ = z(3)
        self.dq_f = z(5)
        self.jint = z(5)
        self.a_prev = z(5)
        self.stall_t = torch.zeros_like(self.p)
        self.best = torch.full((n,), 9.0, device=dev)
        self.lost_t = torch.zeros_like(self.p)
        self.regrasp = torch.zeros(n, dtype=torch.bool, device=dev)
        self.app = z(2)
        self.z_grasp = z()
        self.clk = z()  # reference clock (steps), slowed by the time warp
        self.done_t = torch.zeros(n, dtype=torch.long, device=dev)
        self.q_T = torch.ones(n, device=dev)
        # per-episode variety
        self.speed = torch.ones(n, device=dev)
        self.tilt_fwd = torch.full((n,), self.TILT, device=dev)
        self.tilt_eff = self.tilt_fwd.clone()
        self.roll_off = z()
        self.hover = torch.full((n,), self.HOVER, device=dev)
        self.arc_x = z()
        self.style = torch.zeros_like(self.p)
        self.style_ofs = z()
        self.park_home = torch.zeros(n, dtype=torch.bool, device=dev)
        # stats
        self.track_err = z()
        self.da = z()
        self.reached = torch.zeros((n, LAST + 1), dtype=torch.bool, device=dev)
        self.n_miss = 0
        self.n_lost = 0
        self.ph_steps = torch.zeros(LAST + 1, device=dev)
        self.reset(torch.arange(n, device=dev))

    # ------------------------------------------------------------------ episode
    def reset(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if not k:
            return
        dev = self.dev
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=dev)  # noqa: E731
        for t in (self.p, self.t, self.dwell, self.stall_t, self.lost_t, self.done_t):
            t[ids] = 0
        self.clk[ids] = 0.0
        self.prev_pc[ids] = -1
        self.best[ids] = 9.0
        self.integ[ids] = 0.0
        self.dq_f[ids] = 0.0
        self.jint[ids] = 0.0
        self.a_prev[ids] = 0.0
        self.q_move[ids] = False
        self.regrasp[ids] = False
        self.reached[ids] = False
        self.speed[ids] = u(*self.SPEED)
        self.tilt_fwd[ids] = self.TILT + u(-self.TILT_J, self.TILT_J)
        self.roll_off[ids] = u(-self.ROLL_J, self.ROLL_J)
        self.hover[ids] = self.HOVER * u(1 - self.HOVER_J, 1 + self.HOVER_J)
        self.arc_x[ids] = u(0.0, self.ARC_J)
        self.app[ids] = torch.stack((u(-self.APP_J, self.APP_J), u(0.0, 0.5 * self.APP_J)), -1)
        styles = {"reach": 0, "lazy": 1, "straight": 2, "rand": 3}
        if self.STYLE in styles:
            self.style[ids] = styles[self.STYLE]
        else:  # mix
            r = torch.rand(k, device=dev)
            self.style[ids] = torch.where(r < 0.5, 0, torch.where(r < 0.7, 1, torch.where(r < 0.9, 2, 3)))
        self.style_ofs[ids] = u(-0.06, 0.06)
        self.park_home[ids] = torch.rand(k, device=dev) < self.PARK_HOME

    # ------------------------------------------------------------------ geometry
    def _yaw(self) -> torch.Tensor:
        x, y, z, w = self.robot.data.root_quat_w.torch.unbind(-1)  # xyzw (Isaac Lab 3)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def frame(self):
        """Robot axes in the env frame: travel x_r (n, 2), y_r (n, 2) (the arm reaches along -y_r), pan axis xy now."""
        yaw = self._yaw()
        xr = torch.stack((torch.cos(yaw), torch.sin(yaw)), -1)
        yr = torch.stack((-torch.sin(yaw), torch.cos(yaw)), -1)
        root = self.robot.data.root_pos_w.torch[:, :2] - self.env.scene.env_origins[:, :2]
        pan = root + xr * T._PAN_XY[0] + yr * T._PAN_XY[1]
        return xr, yr, pan

    def root_z(self) -> torch.Tensor:
        return self.robot.data.root_pos_w.torch[:, 2] - self.env.scene.env_origins[:, 2]

    def slide_q(self) -> torch.Tensor:
        return T._state(self.env)["slide_q"][:, self.index]

    def slide_on(self) -> bool:
        return bool(T.SLIDE) and T.SLIDE_MODE == "track"

    def pan_at(self, q: torch.Tensor) -> torch.Tensor:
        """Pan axis xy with the carriage at q (n,)."""
        xr, _, pan = self.frame()
        if not T.SLIDE:
            return pan
        return pan + xr * _col(q - self.slide_q())

    def plan_q(self, xy: torch.Tensor) -> torch.Tensor:
        """Carriage position (n,) for a comfortable reach to xy (n, 2): grid search over [-SLIDE_MAX, SLIDE_MAX]."""
        xr, yr, pan = self.frame()
        q_now = self.slide_q()
        p0 = pan - xr * _col(q_now)  # pan axis at q = 0
        d = xy - p0
        lat0 = (d * xr).sum(-1)
        fwd = -(d * yr).sum(-1)
        qg = torch.linspace(-T.SLIDE_MAX, T.SLIDE_MAX, 57, device=self.dev).unsqueeze(0)
        lat = lat0.unsqueeze(-1) - qg
        f = fwd.unsqueeze(-1)
        r = torch.sqrt(lat * lat + f * f)
        ang = torch.atan2(lat.abs(), f)  # 0 straight ahead, pi/2 beside the base
        straight = torch.where(self.style == 2, 4.0, 1.0).unsqueeze(-1)
        w_move = torch.where(self.style == 1, 1.5, 0.08).unsqueeze(-1)
        ofs = torch.where(self.style == 3, self.style_ofs, torch.zeros_like(self.style_ofs)).unsqueeze(-1)
        ang_o = torch.atan2((lat - ofs).abs(), f)
        cost = ((self.R_LO - r).clamp(min=0) / 0.02) ** 2 + ((r - self.R_HI).clamp(min=0) / 0.02) ** 2
        cost = cost + ((ang - self.A_MAX).clamp(min=0) / 0.2) ** 2 + 0.3 * straight * (ang_o / self.A_MAX) ** 2
        cost = cost + 100.0 * (r < self.R_MIN).float()
        cost = cost + w_move * (qg - q_now.unsqueeze(-1)).abs() / 0.1
        return qg.expand_as(cost).gather(1, cost.argmin(-1, keepdim=True)).squeeze(-1)

    def park_point(self, q_end: torch.Tensor) -> torch.Tensor:
        """Root-relative park point (BITIDY_CB_IDLE_FWD ahead of the base, IDLE_Z over the root), with the carriage at q_end."""
        xr, yr, pan = self.frame()
        if T.SLIDE:
            pan = pan + xr * _col(q_end - self.slide_q())
        xy = pan - yr * _f("BITIDY_CB_IDLE_FWD", 0.09)
        return torch.cat((xy, _col(self.root_z() + _f("BITIDY_CB_IDLE_Z", 0.16))), -1)

    def path_top(self, a: torch.Tensor, b: torch.Tensor, pos_all, rims, own: torch.Tensor, r_clr: float | torch.Tensor):
        """(n,) highest obstacle top (vessel rims other than ``own``, basket walls, rack funnel) within reach of the
        horizontal path a -> b (n, 2), grown by r_clr."""
        env = self.env
        g = T._geo_t(self.dev)
        rc = r_clr if torch.is_tensor(r_clr) else torch.full((self.n,), r_clr, device=self.dev)
        top = torch.full((self.n,), base.TABLE_TOP, device=self.dev)
        d = _seg_dist(a, b, pos_all[..., :2])
        near = (d < g["r_top"][T.obj_type(self.dev)].unsqueeze(0) + rc.unsqueeze(-1)) & ~own
        top = torch.maximum(top, torch.where(near, rims, torch.full_like(rims, base.TABLE_TOP)).max(-1).values)
        bk = T.baskets(env)
        db = _seg_dist(a, b, bk[..., :2])
        nb = (db < 0.105 + rc.unsqueeze(-1)).any(-1)
        top = torch.where(nb, top.clamp(min=T.B_TOP_Z), top)
        if T.RACK:
            rxy = a.new_tensor(T.RACK_XY).view(1, 1, 2).expand(self.n, 1, 2)
            nr = _seg_dist(a, b, rxy).squeeze(-1) < 0.065 + rc
            top = torch.where(nr, top.clamp(min=T.RACK_TOP_Z), top)
        return top

    # ------------------------------------------------------------------ IK
    def ik_step(self, x_d, v_ff, d_point, omega, use5, roll_goal):
        """Arm actions (n, 5): primary pad -> x_d (+ feed-forward v_ff per step), secondary pointing d_point (4 joints;
        roll to roll_goal) or horizontal angular velocity omega (use5: 5 joints incl. roll), joint-limit avoidance."""
        env, ik, robot = self.env, self.ik, self.robot
        pad = base.pad_center(env, self.arm)
        body = robot.data.body_pos_w.torch[:, ik.body] - env.scene.env_origins
        jac_all = robot.data.body_link_jacobian_w.torch[:, ik.jac_body]
        e1 = self.GAIN * (x_d + self.integ - pad) + self.FF * v_ff
        q_all = robot.data.joint_pos.torch
        lim_all = robot.data.soft_joint_pos_limits.torch
        out = []
        for five in (False, True):
            cols, jidx = (self.cols5, self.j5) if five else (self.cols4, self.j4)
            nj = len(cols)
            jac = jac_all[:, :, cols]
            jv, jw = jac[:, :3], jac[:, 3:]
            jp = jv - _skew(pad - body) @ jw
            eye3 = torch.eye(3, device=self.dev)
            eyen = torch.eye(nj, device=self.dev)
            jp_pinv = jp.transpose(1, 2) @ torch.linalg.inv(jp @ jp.transpose(1, 2) + self.DAMP * eye3)
            dq1 = (jp_pinv @ e1.unsqueeze(-1)).squeeze(-1)
            null = eyen - jp_pinv @ jp
            if five:  # held vessel re-uprighting: horizontal gripper angular velocity omega
                j2 = jw[:, :2]
                e2 = omega[:, :2]
                reg = 1e-3
            else:  # jaw pointing (the axis is not constrained about itself)
                axis = torch.nn.functional.normalize(pad - body, dim=-1)
                j2 = jw - axis.unsqueeze(-1) * (axis.unsqueeze(1) @ jw)
                e2 = self.K_POINT * torch.cross(axis, d_point, dim=-1)
                reg = 1e-2
            bm = j2 @ null
            rhs = (e2 - (j2 @ dq1.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)
            dq2 = (bm.transpose(1, 2) @ torch.linalg.solve(bm @ bm.transpose(1, 2) + reg * torch.eye(bm.shape[1], device=self.dev), rhs)).squeeze(-1)
            q = q_all[:, jidx]
            lim = lim_all[:, jidx]
            mid, half = 0.5 * (lim[..., 0] + lim[..., 1]), (0.5 * (lim[..., 1] - lim[..., 0])).clamp(min=1e-3)
            rel = (q - mid) / half
            w = ((rel.abs() - 0.8) / 0.2).clamp(0.0, 1.0)
            z3 = -self.K_LIM * 0.02 * w * torch.sign(rel)
            # priority in the step budget: the pad task first (one scale keeps its direction), the null-space motions
            # (rate limited to SEC_MAX) only with what is left of DQ_MAX
            # null-space motions rate limited (SEC_MAX; carrying SEC_MAX_CARRY); the pad task keeps its direction up to
            # DQ1_MAX. The joints are then saturated one by one: the action is a lead on the PD target, i.e. a torque
            # (a shoulder holding the arm out needs a large lead for a small motion), so no common scale.
            sec = (null @ (dq2 + z3).unsqueeze(-1)).squeeze(-1)
            sm = sec.abs().max(-1, keepdim=True).values.clamp(min=1e-9)
            smax = self.SEC_MAX_CARRY if five else self.SEC_MAX
            sec = sec * (smax / sm).clamp(max=1.0)
            dq1 = dq1 * (self.DQ1_MAX / dq1.abs().max(-1, keepdim=True).values.clamp(min=self.DQ1_MAX))
            dq = dq1 + sec
            if not five:  # wrist roll straight to its goal (ramped)
                q_roll = q_all[:, ik.roll]
                dq = torch.cat((dq, _col((roll_goal - q_roll).clamp(-0.02, 0.02))), -1)
            out.append(dq)
            if five == bool(use5[0]):
                self._dbg = (e1[0], (jp @ dq1.unsqueeze(-1)).squeeze(-1)[0], dq[0], sec[0], z3[0], dq2[0])
        dq = torch.where(_col(use5), out[1], out[0])
        self.dq_f = self.SMOOTH * self.dq_f + (1 - self.SMOOTH) * dq
        dq = self.dq_f
        # joint-space integral (PI on the joint motion): builds the lead that holds the arm against gravity / friction
        self.jint = (self.jint + self.KJ * dq).clamp(-self.JINT_MAX, self.JINT_MAX)
        dq = (dq + self.jint).clamp(-self.DQ_MAX, self.DQ_MAX)
        q = q_all[:, self.j5]
        if self.ACT == "lead":  # target = present + 0.033 a
            act = dq / ARM_SCALE
        else:  # ArmIK convention (V2): aim the targets at position + step
            q_t = robot.data.joint_pos_target.torch[:, self.j5]
            act = (q + dq - q_t) / ARM_SCALE
        if os.environ.get("BITIDY_CB3_DEBUG") == "2" and int(env.episode_length_buf[0]) % 5 == 0:
            r4 = lambda v: [round(x, 4) for x in v.tolist()]  # noqa: E731
            e1d, jd, dqd, secd, z3d, dq2d = self._dbg
            print(f"[cb3j {self.arm[6:]}] t={int(env.episode_length_buf[0])} q={r4(q[0])} q_t={r4(robot.data.joint_pos_target.torch[0, self.j5])} "
                  f"lim_lo={r4(robot.data.soft_joint_pos_limits.torch[0, self.j5, 0])} lim_hi={r4(robot.data.soft_joint_pos_limits.torch[0, self.j5, 1])} "
                  f"five={bool(use5[0])} e1={r4(e1d)} J.dq1={r4(jd)} dqm={r4(dqd)} sec={r4(secd)} z3={r4(z3d)} dq2={r4(dq2d)} dq={r4(dq[0])} act={r4(act[0])} pad={r4(pad[0])}", flush=True)
        return act.clamp(-1.0, 1.0), pad

    # ------------------------------------------------------------------ per step
    def act(self, active: torch.Tensor, started: torch.Tensor, c: dict, lock_ok: torch.Tensor):
        env, n, dev = self.env, self.n, self.dev
        p = self.p
        fixed, moving, pad = T.jaw_points(env, self.arm)
        obj, rc, typ = c["pos"], c["rim"], c["typ"]
        is_cup = typ == T.CUP
        g = T._geo_t(dev)
        up3 = obj.new_tensor((0.0, 0.0, 1.0))
        xr, yr, pan = self.frame()
        q_now = self.slide_q()

        # control phase: inactive / not started arms go to (and stay at) the park point
        working = active & started
        pc = torch.where(working, p, torch.full_like(p, PARK))

        # ---- grasp geometry (V2 rim pinch)
        ax = torch.nn.functional.normalize(moving[:, :2] - fixed[:, :2], dim=-1)
        u_new = torch.nn.functional.normalize(0.6 * self.u + 0.4 * ax, dim=-1)
        self.u = torch.where(_col(pc <= HOVER_P), u_new, self.u)
        dp = torch.where(is_cup, self.PINCH_T[0], self.PINCH_T[1])
        rf = c["r_in"] - self.FIX_IN
        if self.PINCH_TAPER:
            rf = rf - dp * torch.where(is_cup, math.tan(T.CUP_GEO["alpha"]), math.tan(T.BOWL_GEO["alpha"]))
        g_fixed = torch.cat((rc[:, :2] + self.u * _col(rf), _col(rc[:, 2] - dp)), -1)
        self.gpad = torch.where(_col(pc <= HOVER_P), g_fixed + (pad - fixed), self.gpad)
        # held: pads on the vessel's rim circle (vessel frame; the deep pinch sits below the env's near_rim window)
        from isaaclab.utils.math import quat_apply as _qa

        n_up = _qa(c["quat"], up3.expand_as(obj))
        v = pad - rc
        h = (v * n_up).sum(-1)
        radial = torch.linalg.vector_norm(v - _col(h) * n_up, dim=-1)
        rim_d = torch.sqrt((radial - g["r_top"][typ]) ** 2 + h * h)
        near = rim_d < self.HELD_D
        self.rim_d = rim_d
        off_new = (obj - pad).clamp(-0.08, 0.08)
        upd = ((pc >= CLOSE) & (pc <= LOWER) & near) | (pc < CLOSE)
        self.off = torch.where(_col(upd), off_new, self.off)
        self.off_f = torch.where(_col(pc <= CLOSE), self.off, 0.85 * self.off_f + 0.15 * self.off)
        rel = torch.where(is_cup, self.REL_ABOVE[0], self.REL_ABOVE[1])
        pitch = torch.where(is_cup, T.CUP_GEO["pitch"], T.BOWL_GEO["pitch"])
        rel = torch.maximum(rel, dp - pitch + self.NEST_CLR)
        rel = torch.where(c["depth"] > 0, rel, torch.full_like(rel, self.REL_EMPTY))
        # far place (from the pan axis where the carriage will be): aim a little nearer inside the tolerance
        pan_pl = self.pan_at(self.plan_q(c["axis"])) if self.slide_on() else pan
        to_pl = c["axis"] - pan_pl
        r_pl = torch.linalg.vector_norm(to_pl, dim=-1)
        bias_max = torch.where(c["depth"] > 0, self.REACH_BIAS[1], self.REACH_BIAS[0])
        if T.RACK:
            bias_max = torch.where(T.rack_slot(env, c["slot"]), torch.full_like(bias_max, self.REACH_BIAS[1]), bias_max)
        bias = torch.minimum((r_pl - self.FAR_R[1] + 0.02).clamp(min=0.0), bias_max)
        axis_b = c["axis"] - to_pl / _col(r_pl.clamp(min=1e-6)) * _col(bias)
        place_xy = axis_b - self.off_f[:, :2]
        lower_z = c["nest_z"] + rel - self.off_f[:, 2]
        far = ((r_pl - self.FAR_R[0]) / (self.FAR_R[1] - self.FAR_R[0])).clamp(0.0, 1.0)
        self.tilt_eff = torch.where(pc <= HOVER_P, self.tilt_fwd + self.TILT_FAR * far, self.tilt_eff)

        # hover point: above the grasp, slanted approach (APP_J), hover height jitter
        tg = torch.stack((-self.u[:, 1], self.u[:, 0]), -1)
        app_xy = tg * self.app[:, :1] - self.u * self.app[:, 1:2]  # radial part only inward (fixed jaw inside the wall)
        hov_dir = torch.cat((app_xy, torch.ones_like(app_xy[:, :1])), -1)
        hov_dir = torch.nn.functional.normalize(hov_dir, dim=-1)
        hover_pt = self.gpad + hov_dir * _col(self.hover / hov_dir[:, 2])

        # ---- phase goals (live)
        park_q = torch.where(self.park_home, torch.zeros_like(q_now), self.q1)
        goal = self.release.clone()
        goal = torch.where(_col(pc == RISE) | _col(pc == HOVER_P), hover_pt, goal)
        goal = torch.where(_col((pc == DOWN) | (pc == CLOSE)), self.gpad, goal)
        goal = torch.where(_col(pc == CARRY), torch.cat((place_xy, _col(self.carry_z)), -1), goal)
        goal = torch.where(_col(pc == LOWER), torch.cat((place_xy, _col(lower_z)), -1), goal)
        goal = torch.where(_col(pc == UP), self.release + up3 * self.UP_DZ, goal)
        goal = torch.where(_col(pc == PARK), self.park_point(torch.where(working, park_q, q_now)), goal)

        # ---- segment start (phase change): duration from the limits, arc, slide plan
        changed = pc != self.prev_pc
        if bool(changed.any()):
            self._start_segment(changed, pc, pad, goal, c, working, q_now)
            self.z_grasp = torch.where(changed & (pc == LIFT), obj[:, 2], self.z_grasp)
        self.prev_pc = pc.clone()
        goal = torch.where(_col(pc == LIFT), torch.cat((self.x0[:, :2], _col(self.carry_z)), -1), goal)

        # ---- reference (min-jerk with live goal, arc, dwell)
        tt = self.clk
        tau = tt / self.seg_T
        s, ds = _mj(tau)
        b, db = _bump(tau)
        moving_seg = (self.t >= self.dwell) & (tau < 1.0)
        # time warp: the reference (and the slide on the same clock) waits while the pads lag behind it
        lag = torch.linalg.vector_norm(self.x0 + _col(s) * (goal - self.x0) + up3 * _col(self.arc_h * b) - pad, dim=-1)
        rate = ((self.WARP[1] - lag) / (self.WARP[1] - self.WARP[0])).clamp(0.0, 1.0)
        rate = torch.where(self.t >= self.dwell, rate.clamp(min=0.05), torch.zeros_like(rate))
        x_d = self.x0 + _col(s) * (goal - self.x0)
        x_d[:, 2] += self.arc_h * b
        v_ff = (goal - self.x0) * _col(ds / self.seg_T) + up3 * _col(self.arc_h * db / self.seg_T)
        v_ff = torch.where(_col(moving_seg), v_ff * _col(rate), torch.zeros_like(v_ff))
        # slide on the same clock (its own duration inside the segment)
        if self.slide_on():
            st = T._state(env)
            tq = tt / self.q_T
            sq, _ = _mj(tq)
            qc = self.q0 + sq * (self.q1 - self.q0)
            wr = self.q_move & working
            # park: inactive / idle arms may also bring the carriage home
            st["slide_target"][:, self.index] = torch.where(wr, qc, st["slide_target"][:, self.index])

        # ---- orientation targets
        out_dir = torch.nn.functional.normalize(goal[:, :2] - pan, dim=-1)
        d_point = torch.nn.functional.normalize(torch.cat((self.tilt_eff.unsqueeze(-1) * out_dir, -torch.ones_like(out_dir[:, :1])), -1), dim=-1)
        from isaaclab.utils.math import quat_apply

        zz = up3.expand_as(obj)
        upv = quat_apply(c["quat"], zz)
        turn = (pc >= LIFT) & (pc <= LOWER) & working
        omega = torch.where(_col(turn), self.UP_K * torch.cross(upv, zz, dim=-1), torch.zeros_like(upv))
        use5 = (pc >= LIFT) & (pc <= UP) & working & (self.UP_K > 0)
        roll_goal = self.ik.roll_home + self.roll_off

        # ---- integral (near the reference only), never pushing down on the approach
        e_ref = x_d - pad
        close_ref = torch.linalg.vector_norm(e_ref, dim=-1) < 0.03
        self.integ = torch.where(_col(close_ref), self.integ + self.KI * e_ref, 0.98 * self.integ).clamp(-self.I_MAX, self.I_MAX)
        self.integ[:, 2] = torch.where(pc <= DOWN, self.integ[:, 2].clamp(min=0.0), self.integ[:, 2])

        act, _ = self.ik_step(x_d, v_ff, d_point, omega, use5, roll_goal)
        grip = torch.where(working & (pc >= CLOSE) & (pc < OPEN), -1.0, 1.0)
        self.da = (act - self.a_prev).abs().mean(-1)
        self.a_prev = act
        self.track_err = torch.linalg.vector_norm(e_ref, dim=-1)

        # ---- phase transitions
        err = torch.linalg.vector_norm(goal - pad, dim=-1)
        seg_done = tau >= 1.0
        better = err < self.best - 0.001
        self.best = torch.where(better, err, self.best)
        self.stall_t = torch.where(better | ~seg_done, 0, self.stall_t + 1)
        stalled = self.stall_t > 20
        self.done_t = torch.where(seg_done, self.done_t + 1, 0)
        late = self.done_t > self.SETTLE
        dxy = torch.linalg.vector_norm(obj[:, :2] - c["axis"], dim=-1)
        slide_still = (q_now - T._state(env)["slide_target"][:, self.index]).abs() < 0.0015 if T.SLIDE else torch.ones_like(working)
        lifted = obj[:, 2] > self.z_grasp + 0.012
        zerr = (goal[:, 2] - pad[:, 2]).abs()

        adv = torch.zeros_like(working)
        adv |= (pc == RISE) & seg_done & ((err < 0.02) | (stalled & (err < 0.04)) | late)
        adv |= (pc == HOVER_P) & seg_done & slide_still & ((err < self.HOVER_TOL) | (stalled & (err < 0.02)) | late)
        adv |= (pc == DOWN) & seg_done & ((err < self.GRASP_TOL) | (stalled & (err < 0.012)) | late)
        adv |= (pc == CLOSE) & (self.t >= self.CLOSE_STEPS)
        adv |= (pc == LIFT) & seg_done & ((zerr < 0.015) | stalled | late) & lock_ok
        adv |= (pc == CARRY) & seg_done & ((err < 0.01) | (stalled & (err < 0.03)) | late)
        low_ok = seg_done & (err < 0.006) & (dxy < self.CENTRE)
        low_ok |= (dxy < self.OVER_OK) & (self.done_t > self.LOWER_DROP)
        low_ok |= seg_done & stalled & (dxy < self.OVER_OK) & (err < 0.015)
        low_ok |= self.done_t > 3 * self.SETTLE  # give up: let go where it is
        adv |= (pc == LOWER) & low_ok
        adv |= (pc == OPEN) & (self.t >= self.OPEN_STEPS)
        adv |= (pc == UP) & seg_done & ((err < 0.012) | stalled | late)
        adv &= working & (p < LAST)

        new_p = torch.where(adv, p + 1, p)
        # missed grasp: the lift is under way but the vessel stays put / is not between the jaws -> regrasp
        miss = working & (pc == LIFT) & (tau > 0.6) & (~lifted | ~near)
        # lost while carrying / lowering -> open, up, retry
        self.lost_t = torch.where(working & (pc >= LIFT) & (pc <= LOWER) & ~near, self.lost_t + 1, 0)
        lost = (self.lost_t > self.LOST_STEPS) & (pc >= CARRY)
        new_p = torch.where(miss | lost, torch.full_like(p, OPEN), new_p)
        self.regrasp |= miss | lost
        self.n_miss += int(miss.sum())
        self.n_lost += int(lost.sum())
        self.ph_steps += torch.bincount(pc[working], minlength=LAST + 1)[: LAST + 1].float()
        self.p = torch.where(working, new_p, p)
        moved = working & (self.p != p)
        self.t = torch.where(moved, 0, self.t + 1)
        self.clk = torch.where(moved, 0.0, self.clk + rate)
        self.done_t = torch.where(moved, 0, self.done_t)
        self.best = torch.where(moved, 9.0, self.best)
        self.stall_t = torch.where(moved, 0, self.stall_t)
        self.lost_t = torch.where(moved, 0, self.lost_t)
        idx = torch.arange(n, device=dev)
        self.reached[idx, self.p] |= working
        self.release = torch.where(_col(working & moved & (self.p == OPEN)), pad, self.release)

        if os.environ.get("BITIDY_CB3_DEBUG") and int(env.episode_length_buf[0]) % 10 == 0 and bool(working[0]):
            r3 = lambda v: [round(x, 3) for x in v[0].tolist()]  # noqa: E731
            print(f"[cb3 {self.arm[6:]}] t={int(env.episode_length_buf[0])} p={_NAMES[int(pc[0])]} tseg={int(self.t[0])}/"
                  f"{float(self.seg_T[0]):.0f} err={float(err[0]):.4f} trk={float(self.track_err[0]):.4f} pad={r3(pad)} goal={r3(goal)} "
                  f"xd={r3(x_d)} obj={r3(obj)} q={float(q_now[0]):.3f}->{float(self.q1[0]):.3f} arc={float(self.arc_h[0]):.3f} "
                  f"integ={r3(self.integ)} tilt={float(T.tilt(c['quat'])[0]):.2f} near={bool(near[0])} da={float(self.da[0]):.3f}",
                  flush=True)
        return torch.cat((act, grip.unsqueeze(-1)), -1)

    def _start_segment(self, m, pc, pad, goal, c, working, q_now) -> None:
        """New segment where m: start = present pads, duration from the per-phase limits (and the slide move), arc over
        the obstacles of the path, pause, slide plan."""
        env = self.env
        self.x0 = torch.where(_col(m), pad, self.x0)
        self.t = torch.where(m, 0, self.t)
        self.clk = torch.where(m, 0.0, self.clk)
        self.done_t = torch.where(m, 0, self.done_t)
        self.best = torch.where(m, 9.0, self.best)
        self.stall_t = torch.where(m, 0, self.stall_t)
        pos_all, rims, own = c["pos_all"], c["rims"], c["own"]
        g = T._geo_t(self.dev)
        r_v = g["r_top"][c["typ"]]
        # carry height (latched at LIFT start): vessel bottom CARRY_CLEAR above the obstacles of the carry path
        place_xy = c["axis"] - self.off[:, :2]
        top_c = self.path_top(pad[:, :2], place_xy, pos_all, rims, own, r_v + 0.02)
        cz = (top_c + self.CARRY_CLEAR - self.off[:, 2]).clamp(max=self.ZMAX)
        cz = torch.maximum(cz, pad[:, 2] + 0.03)
        self.carry_z = torch.where(m & (pc == LIFT), cz.clamp(max=self.ZMAX), self.carry_z)
        if bool((m & (pc == LIFT)).any()):  # goal of LIFT was built with the old carry_z / x0: rebuild here
            lift_pt = torch.cat((pad[:, :2], _col(self.carry_z)), -1)
            goal = torch.where(_col(m & (pc == LIFT)), lift_pt, goal)
        dist = torch.linalg.vector_norm(goal - pad, dim=-1)
        # arc for transit segments (RISE, PARK) over the path's obstacles (jaw tips TIP_CLEAR above)
        top_t = self.path_top(pad[:, :2], goal[:, :2], pos_all, rims, own, torch.full_like(r_v, 0.03))
        need = top_t + self.TIP_CLEAR - 0.5 * (pad[:, 2] + goal[:, 2])
        transit = (pc == RISE) | (pc == PARK)
        arc = torch.where(transit, need.clamp(min=0.0) + self.arc_x, torch.zeros_like(need))
        arc = torch.minimum(arc, (self.ZMAX - torch.maximum(pad[:, 2], goal[:, 2])).clamp(min=0.0))
        arc = torch.where(transit & (dist < 0.03), torch.zeros_like(arc), arc)
        self.arc_h = torch.where(m, arc, self.arc_h)
        path = dist + 1.2 * arc
        v = torch.full_like(dist, self.V_FREE)
        a = torch.full_like(dist, self.A_FREE)
        v = torch.where(pc == CARRY, self.V_CARRY, v)
        a = torch.where(pc == CARRY, self.A_CARRY, a)
        v = torch.where(pc == DOWN, self.V_DOWN, v)
        v = torch.where(pc == LIFT, self.V_LIFT, v)
        a = torch.where(pc == LIFT, self.A_CARRY, a)
        v = torch.where(pc == LOWER, self.V_LOWER, v)
        a = torch.where(pc == LOWER, self.A_CARRY, a)
        v = torch.where(pc == UP, self.V_UP, v)
        sp = torch.where(working, self.speed, torch.ones_like(self.speed))
        tsec = torch.maximum(1.875 * path / v, torch.sqrt(5.774 * path / a)) / sp
        tsec = tsec.clamp(min=self.T_MIN)
        hold = (pc == HOVER_P) | (pc == CLOSE) | (pc == OPEN)
        tsec = torch.where(hold, torch.full_like(tsec, 0.2), tsec)
        # slide plan: RISE -> comfortable for the grasp point, CARRY -> for the place point, PARK -> home or stay
        q1 = q_now.clone()
        qmove = torch.zeros_like(m)
        if self.slide_on():
            qg = self.plan_q(goal[:, :2])
            qp = self.plan_q(c["axis"])
            park_q = torch.where(self.park_home, torch.zeros_like(q_now), q_now)
            q1 = torch.where(pc == RISE, qg, q1)
            q1 = torch.where(pc == CARRY, qp, q1)
            q1 = torch.where(pc == PARK, park_q, q1)
            qmove = ((pc == RISE) | (pc == CARRY) | (pc == PARK)) & working & ((q1 - q_now).abs() > 0.002)
            tq = 1.875 * (q1 - q_now).abs() / self.SLIDE_V
            tsec = torch.where(qmove, torch.maximum(tsec, tq), tsec)
            # the slide moves under the arm's goal too: RISE / CARRY goals are world points (fine); the park point is
            # root-relative and recomputed live
            self.q_T = torch.where(m, (tq.clamp(min=0.1) / DT), self.q_T)
        self.q0 = torch.where(m, q_now, self.q0)
        self.q1 = torch.where(m, q1, self.q1)
        self.q_move = torch.where(m, qmove, self.q_move)
        self.seg_T = torch.where(m, tsec / DT, self.seg_T)
        # pause before the move (variety): hover, carry, open, park
        pz = (pc == HOVER_P) | (pc == CARRY) | (pc == OPEN) | (pc == PARK)
        pause = pz & working & (torch.rand(self.n, device=self.dev) < self.PAUSE[0])
        dw = (torch.rand(self.n, device=self.dev) * self.PAUSE[1] / DT).long()
        self.dwell = torch.where(m, torch.where(pause, dw, 0), self.dwell)


class CupBasketScriptV3:
    """Both arms at once, each on its command slot; row lock only where the two placements come close."""

    START_DELAY = int(_f("BITIDY_CB_START_DELAY", 5))
    RETRIES = int(_f("BITIDY_CB_RETRIES", 1))
    CLR_D = _f("BITIDY_CB3_CLR_D", 0.15)
    CLR_SEG = _f("BITIDY_CB3_CLR_SEG", 0.08)
    STATS = os.environ.get("BITIDY_CB3_STATS", "1") == "1"

    def __init__(self, env):
        self.env = env
        self.arms = [Arm3(env, a, i) for i, a in enumerate(ARMS)]
        n, dev = env.num_envs, env.device
        self.retries = torch.zeros((n, 2), dtype=torch.long, device=dev)
        self.owner = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.settle = torch.zeros((n, 2), dtype=torch.long, device=dev)
        # stats (all episodes)
        self.ok_latch = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.act_latch = torch.zeros((n, 2), dtype=torch.bool, device=dev)
        self.p_latch = torch.zeros((n, 2), dtype=torch.long, device=dev)
        self.ok_step = torch.full((n, 2), -1, dtype=torch.long, device=dev)
        self.da_sum = torch.zeros((n, 2), device=dev)
        self.trk_sum = torch.zeros((n, 2), device=dev)
        self.n_step = torch.zeros((n, 2), device=dev)
        self.S = {"ep": 0, "joint": 0, "arm_n": [0, 0], "arm_ok": [0, 0], "fail_p": {}, "retry": 0, "t_ok": 0.0,
                  "n_ok": 0, "da": 0.0, "trk": 0.0, "nsm": 0}

    def reset(self, ids: torch.Tensor) -> None:
        if self.STATS and len(ids):
            self._account(ids)
        for a in self.arms:
            a.reset(ids)
        self.retries[ids] = 0
        self.owner[ids] = -1
        self.settle[ids] = 0
        self.ok_latch[ids] = False
        self.act_latch[ids] = False
        self.p_latch[ids] = 0
        self.ok_step[ids] = -1
        self.da_sum[ids] = 0.0
        self.trk_sum[ids] = 0.0
        self.n_step[ids] = 0.0

    def _account(self, ids: torch.Tensor) -> None:
        env = self.env
        fin = getattr(env, "_bi_final", None)
        joint = fin[ids, -1].bool() if fin is not None else torch.zeros(len(ids), dtype=torch.bool, device=env.device)
        S = self.S
        act = self.act_latch[ids]
        keep = act.any(-1)
        for e, row in enumerate(ids.tolist()):
            if not bool(keep[e]):
                continue
            S["ep"] += 1
            S["joint"] += int(joint[e])
            for s in range(2):
                if not bool(act[e, s]):
                    continue
                ok = bool(self.ok_latch[row, s]) or bool(joint[e])
                S["arm_n"][s] += 1
                S["arm_ok"][s] += int(ok)
                if not ok:
                    k = f"{'LR'[s]}{_NAMES[int(self.p_latch[row, s])]}"
                    S["fail_p"][k] = S["fail_p"].get(k, 0) + 1
                elif int(self.ok_step[row, s]) > 0:
                    S["t_ok"] += float(self.ok_step[row, s]) * DT
                    S["n_ok"] += 1
                S["retry"] += int(self.retries[row, s])
                if float(self.n_step[row, s]) > 0:
                    S["da"] += float(self.da_sum[row, s] / self.n_step[row, s])
                    S["trk"] += float(self.trk_sum[row, s] / self.n_step[row, s])
                    S["nsm"] += 1
        if S["ep"]:
            an = [max(v, 1) for v in S["arm_n"]]
            print(f"BITIDY_CB3_STATS n={S['ep']} joint={S['joint'] / S['ep']:.3f} per_arm(L,R)="
                  f"[{S['arm_ok'][0] / an[0]:.3f}, {S['arm_ok'][1] / an[1]:.3f}] n_arm={S['arm_n']} "
                  f"fail_phase={dict(sorted(S['fail_p'].items()))} retries/slot={S['retry'] / max(sum(S['arm_n']), 1):.2f} "
                  f"t_ok={S['t_ok'] / max(S['n_ok'], 1):.1f}s mean|da|={S['da'] / max(S['nsm'], 1):.4f} "
                  f"track={S['trk'] / max(S['nsm'], 1):.4f}m miss={[a.n_miss for a in self.arms]} lost={[a.n_lost for a in self.arms]} "
                  f"phase_s/slot={[round(float(v) * DT / max(sum(S['arm_n']), 1), 1) for v in sum(a.ph_steps for a in self.arms)]}",
                  flush=True)

    def _ctx(self, s: int, a: Arm3, pos_all, rims) -> dict:
        env = self.env
        g = T._geo_t(env.device)
        typ = T.slot_type(env, s)
        axis, nest_z, depth = T.nest_target(env, s, pos_all)
        if T.RACK:  # cup -> rack: let go with the bottom at RACK_REL over the funnel
            rk = T.rack_slot(env, s)
            nest_z = torch.where(rk, torch.full_like(nest_z, T.RACK_REL_Z - a.REL_EMPTY), nest_z)
            depth = torch.where(rk, torch.zeros_like(depth), depth)
        own = torch.arange(T.N_OBJ, device=env.device).unsqueeze(0) == T.slot_obj(env, s).unsqueeze(-1)
        ref = T._pick(T._state(env)["ref"], T.slot_obj(env, s))
        return {"slot": s, "pos": T.slot_pos(env, s, pos_all), "rim": T.rim_center(env, s), "typ": typ,
                "r_in": g["r_in"][typ], "axis": axis, "nest_z": nest_z, "depth": depth, "quat": T.slot_quat(env, s),
                "pos_all": pos_all, "rims": rims, "own": own, "ref_z": ref[:, 2]}

    def act(self) -> torch.Tensor:
        env = self.env
        n = env.num_envs
        pos_all = T.objs_pos(env)
        g = T._geo_t(env.device)
        rims = pos_all[..., 2] + g["rim"][T.obj_type(env.device)].unsqueeze(0)
        started = env.episode_length_buf >= self.START_DELAY
        ctx = [self._ctx(s, a, pos_all, rims) for s, a in enumerate(self.arms)]
        active = [T.slot_active(env, s) for s in range(2)]

        # ---- row lock: needed only where both place points / reach segments come close
        pans = [a.frame()[2] for a in self.arms]
        conflict = (torch.linalg.vector_norm(ctx[0]["axis"] - ctx[1]["axis"], dim=-1) < self.CLR_D)
        conflict |= _seg_seg(pans[0], ctx[0]["axis"], pans[1], ctx[1]["axis"]) < self.CLR_SEG
        conflict &= active[0] & active[1]
        for s, a in enumerate(self.arms):  # the owner gives the row back once it is on its way home
            done = (self.owner == s) & ((a.p >= PARK) | ~active[s])
            self.owner = torch.where(done, -1, self.owner)
        lock_ok = []
        for s, a in enumerate(self.arms):
            want = (a.p == LIFT) & conflict
            take = want & (self.owner == -1)
            self.owner = torch.where(take, s, self.owner)
            lock_ok.append(~conflict | (self.owner == s))

        outs = []
        for s, a in enumerate(self.arms):
            outs.append(a.act(active[s], started, ctx[s], lock_ok[s]))

        # ---- retry: after letting go (UP / PARK) the vessel is not placed, not held, and has come to rest
        prog = T.progress(env)
        for s, a in enumerate(self.arms):
            c = ctx[s]
            placed = T.placed_ok(env, s, pos_all)
            speed = torch.linalg.vector_norm(T._pick(T.objs_vel(env), T.slot_obj(env, s)), dim=-1)
            rest = (speed < 0.02) & ~T.near_rim(env, s)
            off_tgt = ~placed & rest & (T.tilt(c["quat"]) < 0.6)
            cand = active[s] & (a.p >= UP) & off_tgt
            self.settle[:, s] = torch.where(cand, self.settle[:, s] + 1, 0)
            retry = (self.settle[:, s] > 15) & (self.retries[:, s] < self.RETRIES)
            if bool(retry.any()):
                a.p = torch.where(retry, RISE, a.p)
                a.t = torch.where(retry, 0, a.t)
                self.retries[:, s] += retry.long()
                self.settle[:, s] = torch.where(retry, 0, self.settle[:, s])
                if (self.owner == s).any():
                    self.owner = torch.where(retry & (self.owner == s), -1, self.owner)
            # stats latches
            if self.STATS:
                self.act_latch[:, s] |= active[s]
                newly = prog.slot_ok[:, s] & ~self.ok_latch[:, s]
                self.ok_step[:, s] = torch.where(newly, env.episode_length_buf, self.ok_step[:, s])
                self.ok_latch[:, s] |= prog.slot_ok[:, s]
                self.p_latch[:, s] = a.p
                w = active[s] & started & (a.p < PARK)
                self.da_sum[:, s] += torch.where(w, a.da, 0.0)
                self.trk_sum[:, s] += torch.where(w, a.track_err, 0.0)
                self.n_step[:, s] += w.float()
        return torch.cat(outs, -1)
