"""Scripted oracle V4: the exact-state MuJoCo planner (``sim/mj``) under full Isaac physics (11/22, imports 11/23).

``BITIDY_SCRIPT=oracle_cup_basket_v4:CupBasketScriptV4`` with the callback ``oracle_cup_basket_v4.install_v4`` (see
``E:/so101_sim_runs/v4/run_v4.ps1``). The question: how does the planner that works in the MuJoCo replica
(``sim/mj/run.py``) do when Isaac Lab / Newton / MuJoCo-warp simulates the contacts, servos, slide and Fin-Ray blades?

The planner is IMPORTED, not copied (user 11/23: "switch to the current good control logic", parent: keep V4 identical to
the MuJoCo planner going forward): ``sim/mj/planner.py`` (Kin.fk / ik / clearance, grasp_frame, best_pose, cam_angle,
cart_seg / carry_seg / _knots, Plan, all constants) and ``sim/mj/run.py`` (Episode.layout with its RNG, dest, placed,
zone; ArmRunner: the whole decision logic, _plan_pick / _plan_place_impl / _plan_prep / _place_cost / _x_pref, token
rules, retries, unhook). The repo is put on sys.path (V4_REPO) and ``MJ_FINRAY`` defaults to ``prb`` (the planner's
Fin-Ray settings, since the Isaac gripper is the Fin-Ray, ``WX_GRIPPER=finray``). What V4 adds is only the Isaac I/O:

* Kinematic model: ``planner.Kin`` runs on a MuJoCo model of the ISAAC arm (``KinModel``): the sim2real
  ``so101_new_calib.xml`` hung on the Isaac base link with the transform fitted from Newton FK of the Isaac SysID USD
  (exact to um): MuJoCo base = R0 x Isaac base + T0, R0 = Rz(90 deg); joints q_mj = q_isaac + DQ. The bodies / geoms are
  named the way ``Kin._clear_sets`` expects (``<s>_fixed_seg`` / ``<s>_moving_seg`` pads = the PRB blade capsules,
  ``basket<j>``, ``rack``, ``<s>stage``, ``desk``), exported from the MuJoCo scene (``oracle_v4_geom.json``). (The MuJoCo
  scene's own arms sit 1.4 mm off the Isaac pan axes in y, so its model is used for the layout only.)
* State: vessels / joints / slide from Isaac each step (desk frame = Isaac env - (0, DY, TABLE_TOP)); ``run.Episode``
  subclass overrides vessel / arm_x / pan_xy; ``run.ArmRunner`` subclass gives each arm a stand-in ``d`` (qpos slide,
  ctrl slide / gripper) and reads q_cmd / slide / gripper back.
* Actuation: arms via RelativeJointPositionAction (``WX_ARM_ACTION_SCALE=1.0``), target = plan + gravity feed-forward
  (MuJoCo gravity / Isaac kp) + velocity feed-forward (kd/kp x plan speed) + slow integral; slide joint target
  (``BITIDY_CB_SLIDE_JOINT=1``); gripper: the binary action terms are patched (this oracle only) to a continuous per-env
  target = the plan's gripper value (open 0.40, closed -0.35 = fully closed, quintic close, 1.2 s open).
* Layout: ``run.Episode`` on the MuJoCo scene with the same RNG (``default_rng([seed, episode])``), poses written to
  Isaac. The slide stages cannot move per episode here: MJ_RAND_BASE must be 0 (MJ_RAND_PHYS draws are consumed the same
  way but only the MuJoCo side applies them; the reference runs use 0 on both sides).

Knobs: V4_EPISODES [64], V4_SEED [1], V4_EP_LIST, V4_OUT, V4_KI [0.03], V4_I_MAX [0.04], V4_FF [1], V4_VFF [1],
V4_GRIP_CLOSED [planner], V4_VIDEO [0] (-Render task), V4_VIDEO_ENVS [4], V4_VIDEO_OK [3], V4_DEBUG, V4_REPO, and every
MJ_* knob of the planner (same names / defaults as sim/mj, read by the imported modules).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import types

import mujoco
import numpy as np
import torch

from . import cup_basket_env_cfg as T
from . import env_cfg as base

REPO = os.environ.get("V4_REPO", r"D:\work\so101-cupbasket-handoff")
os.environ.setdefault("MJ_FINRAY", "prb")
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from sim.mj import planner as P  # noqa: E402
from sim.mj import run as R  # noqa: E402
from sim.mj import scene as S  # noqa: E402

ARMS = ("robot_left", "robot_right")
SIDES = S.SIDES
CTRL_DT = R.CTRL_DT
SO101 = S.SO101
ARM_J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_HERE = os.path.dirname(os.path.abspath(__file__))
GEOM_JSON = next((p for p in (os.path.join(_HERE, "oracle_v4_geom.json"), os.path.join(REPO, "sim", "bimanual", "oracle_v4_geom.json"))
                  if os.path.exists(p)), None)

# ---------------------------------------------------------------- Isaac <-> MuJoCo SO-101 (fk_compare, 11/22)
FK_R0 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # p_mj_base = R0 p_isaac_base + T0
FK_T0 = np.array([0.015761, -0.020790, -0.032482])
DQ = np.array([0.0, 0.0, -0.111697, 0.0, 0.012822])  # q_mj = q_isaac + DQ (gripper: identical)


def _f(name, d):
    return float(os.environ.get(name, d))


if os.environ.get("V4_GRIP_CLOSED"):
    P.GRIP_CLOSED = _f("V4_GRIP_CLOSED", P.GRIP_CLOSED)
SPEED = _f("V4_SPEED", 1.0)  # scales the planner's speed limits (Isaac's SysID drives are soft: kp 13-54 vs MuJoCo 998)
if SPEED != 1.0:
    P.V_JOINT, P.V_SLIDE, P.V_CART = P.V_JOINT * SPEED, P.V_SLIDE * SPEED, P.V_CART * SPEED
    P.V_JOINT_HELD, P.V_CARRY = P.V_JOINT_HELD * SPEED, P.V_CARRY * SPEED
GATES = tuple(g for g in os.environ.get("V4_GATES", "descend,close,lower,open").split(",") if g)
GATE_TOL = _f("V4_GATE_TOL", 0.015)  # rad: wait at the start of these segments until every arm joint is this close
GATE_MAX = _f("V4_GATE_MAX", 1.5)  # s: at most this long per gate
EJ_V = _f("V4_EJ_V", 1.0)  # nvcomp 11/28: vessel speed [m/s] counted as an ejection spike
CLR_EVERY = int(_f("V4_CLR_EVERY", 3))  # control steps between arm-arm clearance samples (0 = off)
GATE_SETTLE = _f("V4_GATE_SETTLE", 0.0)  # s window: release when the error shrank < GATE_SET_EPS over it (0 = off)
GATE_SET_EPS = _f("V4_GATE_SET_EPS", 0.002)  # rad
PRB, FIX_TIP, PINCH = S.PRB, P.FIX_TIP, P.PINCH
GRIP_OPEN = P.GRIP_OPEN
# User 11/23 (VLA generalisation, collection batch 3): each arm's slide carriage starts at a random position in
# +-V4_SLIDE0 m (per episode, from the layout seed) instead of the rail centre; the planner starts from the measured slide.
SLIDE0 = _f("V4_SLIDE0", 0.0)
PLAYBACK = np.load(os.environ["V4_PLAYBACK"]) if os.environ.get("V4_PLAYBACK") else None  # nvcomp-playback
# User 11/23 ("要跑 ISAAC 運作的"): closed-loop test of the trained pi0.5 in this very scene. V4_POLICY=host:port (the
# batched server sim/vla/serve_batch.py, config pi05_so101_cupbasket_slide) drives both arms + slides instead of the
# planner: every V4_POL_K control steps one batched query per env (observation exactly as the recorder made it: D435 +
# wrist lens images, JPEG round trip, 14-dim state, the same instruction generator), the 30 x 14 chunk feeds the arms'
# q_cmd / grip_cmd / slide_cmd (the same PD path as the collection). An episode succeeds when every commanded vessel is
# placed (run.Episode.placed) for V4_POL_HOLD s; it ends at V4_POL_T s otherwise.
POLICY = os.environ.get("V4_POLICY", "")
POL_K = int(_f("V4_POL_K", 10))
POL_T = _f("V4_POL_T", 60.0)
POL_HOLD = _f("V4_POL_HOLD", 1.5)
# nvcomp 11/26 πRL (RLinf): lockstep chunk queries + finished-episode events for the RLinf env adapter
RL = os.environ.get("V4_RL", "0") == "1"
# 11/23 21:50 (user: ep002 video incomplete): success also needs the vessels LET GO - every gripper tip farther than
# V4_POL_FREE from the opening of every commanded vessel (placed-while-still-held counted before) - and the episode
# runs V4_POL_TAIL s past the success so the release / retreat is on video
POL_FREE = _f("V4_POL_FREE", 0.06)
POL_TAIL = _f("V4_POL_TAIL", 1.0)
# nvcomp 11/26 (user: "按照你說的修正" - DAgger): V4_DAGGER=1 with V4_POLICY + V4_REC=1. The policy drives each episode
# until a random takeover time t_sw ~ U(V4_DG_T) s; then both arms are handed to fresh oracle ArmRunners (coordinator
# included) with the tasks not yet placed, starting from the MEASURED state (a vessel already in the jaws goes straight
# to the place). Only the takeover part is recorded (oracle labels on states the policy led to), successful ones saved.
POL_SHIELD = os.environ.get("V4_POL_SHIELD", "0") == "1"  # runtime L-R contact filter on the policy (PolicyDriver._shield)
POL_SH_LA = int(_f("V4_POL_SH_LA", 8))  # look-ahead in control steps (30 Hz)
TRACE = os.environ.get("V4_TRACE", "0") == "1"  # nvcomp 11/28: per-step policy/state trace
AEGIS = os.environ.get("V4_AEGIS", "0") == "1"  # nvcomp 11/27: AEGIS CBF-QP safety layer on the policy (aegis_arm.py)
DAGGER = os.environ.get("V4_DAGGER", "0") == "1"
DART_S = float(os.environ.get("V4_DART", "0"))  # nvcomp 11/27: DART noise sigma (rad) on executed teacher joint targets
DART_TAU = float(os.environ.get("V4_DART_TAU", "0.5"))  # s correlation time of the DART noise
DART_P = float(os.environ.get("V4_DART_P", "1.0"))  # fraction of episodes with DART noise
DG_T = tuple(float(v) for v in os.environ.get("V4_DG_T", "2,30").split(","))
DG_TMAX = _f("V4_DG_TMAX", 45.0)
# nvcomp-dgevt (12/2): V4_DG_EVT=lo,hi (mm) -> takeover when the policy holds a vessel within V4_DG_EVT_R of a commanded
# vessel resting in the same basket (r ~ U(V4_DG_EVT_R)), less than h ~ U(lo, hi) mm above its rim (see evt_patch.py)
DG_EVT = tuple(float(v) for v in os.environ["V4_DG_EVT"].split(",")) if os.environ.get("V4_DG_EVT") else None
DG_EVT_R = tuple(float(v) for v in os.environ.get("V4_DG_EVT_R", "0.06,0.06").split(","))  # m, U(lo, hi) per episode
# nvcomp-dgfail (12/3): V4_DG_FAIL=lo,hi (s) -> takeover when the policy left a commanded vessel resting in a bad state
# (tilted / perched / dropped) for U(lo, hi) s, or (V4_DG_STALL) holds one in the air without moving (dgfail_patch.py)
DG_FAIL = tuple(float(v) for v in os.environ["V4_DG_FAIL"].split(",")) if os.environ.get("V4_DG_FAIL") else None
DG_STALL = tuple(float(v) for v in os.environ.get("V4_DG_STALL", "3,6").split(","))
RACK_XY, OBJ_TYPE = S.RACK_XY, S.OBJ_TYPE
HOME = R.HOME
EP_T = _f("V4_EP_T", R.EP_T)
tilt_of = R.tilt_of


def _quat_z(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def _add_geom(body, it, name):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom(it["type"])
    sz = list(it["size"]) + [0.0] * (3 - len(it["size"]))
    g.size = sz[:3]
    g.pos = it["pos"]
    g.quat = it["quat"]
    g.contype = g.conaffinity = 1  # planner.Kin._clear_sets keys on contype (never simulated)
    g.mass = 0.0
    g.density = 0.0
    return g


class KinModel:
    """MuJoCo model of one Isaac arm in the planner (desk) frame for ``planner.Kin``: carriage on the stage, prismatic
    ``slide`` along the robot x axis, the sim2real SO-101 hung on it with the fitted base transform, the PRB blade pads
    on its jaws and the static obstacles of the MuJoCo scene (desk, stages, rack, 3 movable baskets)."""

    def __init__(self, side, stage_xy, yaw, root_z, rack=False):
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        robot = mujoco.MjSpec.from_file(SO101)
        car = spec.worldbody.add_body()
        car.name = "carriage_kin"
        car.pos = [float(stage_xy[0]), float(stage_xy[1]), float(root_z)]
        car.quat = _quat_z(yaw)
        car.mass = 0.3
        car.inertia = [1e-3] * 3
        car.explicitinertial = True
        jt = car.add_joint()
        jt.name = "slide"
        jt.type = mujoco.mjtJoint.mjJNT_SLIDE
        jt.axis = [1, 0, 0]
        jt.range = [-S.SLIDE_MAX, S.SLIDE_MAX]
        fr = car.add_frame()
        Rb = FK_R0.T  # MuJoCo base frame in the Isaac base frame
        fr.pos = list(-Rb @ FK_T0)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rb.flatten())
        fr.quat = list(q)
        fr.attach_body(robot.body("base"), f"{side}_", "")  # bodies / joints "<s>_..." as in the MuJoCo scene
        self.side = side
        self.n_pad = 0
        self.obj_q = []
        if GEOM_JSON:
            G = json.load(open(GEOM_JSON))
            holders = {}
            for k, it in enumerate(G["pads"]):
                if it["link"] not in holders:
                    b = spec.body(f"{side}_{it['link']}").add_body()
                    b.name = f"{side}_{'moving' if 'moving' in it['link'] else 'fixed'}_seg"
                    b.mass = 1e-6
                    b.inertia = [1e-12] * 3
                    b.explicitinertial = True
                    holders[it["link"]] = b
                _add_geom(holders[it["link"]], it, f"pad{k}")
            self.n_pad = len(G["pads"])
            bodies = {}
            for it in G["world"] + (G["rack"] if rack else []):
                nm = it["name"]
                if nm == "desk":
                    _add_geom(spec.worldbody, it, "desk")
                    continue
                owner = "rack" if nm.startswith("rack") else nm.split("_")[0]  # Lstage / Rstage
                if owner not in bodies:
                    bodies[owner] = spec.worldbody.add_body()
                    bodies[owner].name = owner
                _add_geom(bodies[owner], it, nm)
            for j in range(3):
                b = spec.worldbody.add_body()
                b.name = f"basket{j}"
                for it in G["basket"]:
                    _add_geom(b, it, f"b{j}_{it['name']}")
            mstl = G.get("mount_stl") or ""
            if not os.path.exists(mstl):  # exported on Windows: resolve in this checkout (Linux VM)
                mstl = os.path.join(REPO, "cad", "finray", "wrist_cam_mount_link.stl")
            if os.path.exists(mstl):  # wrist camera mount (planner.Kin checks it too)
                me = spec.add_mesh()
                me.name = "wrist_cam_mount"
                me.file = mstl
                g = spec.body(f"{side}_gripper").add_geom()
                g.type = mujoco.mjtGeom.mjGEOM_MESH
                g.meshname = "wrist_cam_mount"
                g.contype = g.conaffinity = 1
                g.mass = 0.0
                g.density = 0.0
            for i, items in sorted((G.get("vessels") or {}).items(), key=lambda kv: int(kv[0])):  # other vessels (Kin.sync)
                b = spec.worldbody.add_body()
                b.name = f"obj{i}"
                b.add_freejoint().name = f"obj{i}_free"
                b.mass = 0.02
                b.inertia = [1e-5] * 3
                b.explicitinertial = True
                for k, it in enumerate(items):
                    _add_geom(b, it, f"obj{i}_{k}")
        self.m = spec.compile()
        m = self.m
        self.qa = [m.joint(f"{side}_{j}").qposadr[0] for j in ARM_J]
        self.da = [m.joint(f"{side}_{j}").dofadr[0] for j in ARM_J]
        self.qs = m.joint("slide").qposadr[0]
        self.gripper = m.body(f"{side}_gripper").id
        self.shoulder = m.body(f"{side}_shoulder").id
        nv = sum(1 for k in range(m.nbody) if m.body(k).name.startswith("obj"))
        self.obj_q = [m.joint(f"obj{i}_free").qposadr[0] for i in range(nv)]
        self.obj_b = [m.body(f"obj{i}").id for i in range(nv)]
        self.basket_b = [m.body(f"basket{j}").id for j in range(3)] if GEOM_JSON else []
        # the planner.Kin interface (run.Ids fields it reads)
        self.ids = types.SimpleNamespace(qadr={side: self.qa}, slide_q={side: self.qs}, gripper={side: self.gripper},
                                         grip_q={side: m.joint(f"{side}_gripper").qposadr[0]},
                                         jrange={side: np.array([m.jnt_range[m.joint(f"{side}_{j}").id] for j in ARM_J])},
                                         obj=self.obj_b)
        self.d_g = mujoco.MjData(m)
        self.d_p = mujoco.MjData(m)

    def set_baskets(self, baskets):
        for j, (x, y, yaw) in enumerate(baskets):
            if j < len(self.basket_b):
                self.m.body_pos[self.basket_b[j]] = [x, y, 0.0]
                self.m.body_quat[self.basket_b[j]] = _quat_z(yaw)

    def pan(self, x):
        d = self.d_p
        d.qpos[self.qa] = x[:5]
        d.qpos[self.qs] = x[5]
        mujoco.mj_kinematics(self.m, d)
        return d.xpos[self.shoulder][:2].copy()

    def gravity(self, x):
        """Joint torques that hold the arm still at x (5 arm + slide), arm joints only."""
        d = self.d_g
        d.qpos[self.qa] = x[:5]
        d.qpos[self.qs] = x[5]
        d.qvel[:] = 0
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        out = np.zeros(self.m.nv)
        mujoco.mj_rne(self.m, d, 0, out)
        return out[self.da]


def Kin(km: KinModel, side):
    """``planner.Kin`` on the Isaac arm model."""
    k = P.Kin(km.m, km.ids, side)
    k.km = km
    return k


# ---------------------------------------------------------------- layout (run.Episode.layout on the MuJoCo scene)
_MJ = {}


class Layout:
    """What V4 needs of a ``run.Episode`` layout (desk frame): baskets, pairs, starts, vessel poses (xyz + wxyz)."""

    def __init__(self, ep, rack):
        self.rack = rack
        self.baskets, self.pairs, self.start = list(ep.baskets), list(ep.pairs), ep.start.copy()
        self.presorted, self.pan, self.stage = list(ep.presorted), list(ep.pan), list(ep.stage)
        self.pose = np.array([ep.d.qpos[a:a + 7] for a in ep.ids.obj_q])
        for k in range(2):
            if abs(self.stage[k][0] - S.PAN_X[k]) > 1e-9 or abs(self.stage[k][1] - S.PAN_Y[k]) > 1e-9 or abs(self.stage[k][2] - S.YAW[k]) > 1e-9:
                raise RuntimeError("V4 cannot move the slide stages per episode: set MJ_RAND_BASE=0 (both sides)")


_MC = {}


def mesh_contact(ep):
    """nvcomp 11/26: arm-arm contact on the real meshes - the measured Isaac joints / slides / jaws of both arms put into
    the MuJoCo two-arm scene (vessels parked away), contacts between L and R bodies (as sim/mj/run.py counts them).
    Returns (n_contacts, max penetration m)."""
    m, ids = _MJ[ep.rack]
    if id(m) not in _MC:
        bn = [m.body(b).name for b in range(m.nbody)]
        side = np.array([1 if n.startswith("L_") or n.startswith("Lcarriage") else (2 if n.startswith("R_") or n.startswith("Rcarriage") else 0)
                         for n in bn])
        d = mujoco.MjData(m)
        for i, a in enumerate(ids.obj_q):
            d.qpos[a:a + 3] = [3.0 + 0.3 * i, 3.0, 0.0]
            d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
        _MC[id(m)] = (d, side)
    Sn = ep.script.snap
    return pair_contact(ep, {s: (ep.arm_x(s), float(Sn["grip"][s][ep.row])) for s in SIDES})


def pair_contact(ep, cfg):
    """L-R mesh contacts for explicit configurations cfg = {side: (x6 = 5 joints + slide, jaw)}: (n, max pen m)."""
    m, ids = _MJ[ep.rack]
    if id(m) not in _MC:
        mesh_contact(ep)
    d, side = _MC[id(m)]
    for s in SIDES:
        x, g = cfg[s]
        d.qpos[ids.qadr[s]] = x[:5]
        d.qpos[ids.slide_q[s]] = x[5]
        d.qpos[ids.grip_q[s]] = g
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    n, pen = 0, 0.0
    if d.ncon:
        g1 = side[m.geom_bodyid[d.contact.geom1[: d.ncon]]]
        g2 = side[m.geom_bodyid[d.contact.geom2[: d.ncon]]]
        hit = (g1 > 0) & (g2 > 0) & (g1 != g2)
        n = int(hit.sum())
        if n:
            pen = float(-d.contact.dist[: d.ncon][hit].min())
    return n, pen


def make_layout(seed, e, rack):
    if rack not in _MJ:
        _, m = S.build(rack=rack)
        _MJ[rack] = (m, S.Ids(m))
    m, ids = _MJ[rack]
    rng = np.random.default_rng([seed, e])
    for _ in range(20):  # as run._one
        try:
            ep = R.Episode(m, ids, rng, rack=rack, video_all=False)
            break
        except RuntimeError:
            continue
    return Layout(ep, rack)


# ---------------------------------------------------------------- Isaac adapters of run.Episode / run.ArmRunner
class Episode(R.Episode):
    """``run.Episode`` whose state comes from the Isaac snapshot (dest / placed / zone are the MuJoCo ones)."""

    def __init__(self, script, row, idx, lay: Layout):  # noqa: D107 (no MuJoCo layout here)
        self.script, self.row, self.idx, self.lay = script, row, idx, lay
        self.rack = lay.rack
        self.baskets, self.pairs, self.start, self.presorted = lay.baskets, lay.pairs, lay.start, lay.presorted
        self.pan, self.stage = lay.pan, lay.stage
        self.kin = script.kin
        self.token = None
        self.row_owner = None
        self.t = 0.0
        self.idss = {s: types.SimpleNamespace(act_slide={s: 0}, act_grip={s: 1}, obj=self.kin[s].km.obj_b) for s in SIDES}
        self.ids = self.idss["L"]
        s0 = getattr(script, "slide0", None)
        self.dd = {s: types.SimpleNamespace(qpos=np.zeros(self.kin[s].m.nq),
                                            ctrl=np.array([float(s0[row][a]) if s0 is not None else 0.0, GRIP_OPEN]))
                   for a, s in enumerate(SIDES)}
        self.d = self.dd["L"]
        self.arms = {s: ArmRunner(self, s) for s in SIDES}
        self.diag = {"hinge_q_max": {}, "hinge_qd_max": {}, "moved": {}, "cam": {s: {} for s in SIDES},
                     "track": {s: {} for s in SIDES}, "gate": []}
        self.p0 = None
        for i, j in self.pairs:  # run.Episode.run: arm = side of the vessel start
            s = "L" if self.start[i][0] < 0.5 * (self.pan[0][0] + self.pan[1][0]) else "R"
            self.arms[s].tasks.append((i, j))
        self.done = False
        self.t_placed, self.t_success = 0.0, None
        self.tk = False
        self.t_sw = float(np.random.default_rng(int(script.seed) * 100003 + idx).uniform(*DG_T)) if DAGGER else 1e9
        self._evt = None
        if DAGGER and DG_EVT:  # nvcomp-dgevt
            self.t_sw = 1e9
            rg_ = np.random.default_rng(int(script.seed) * 100019 + idx)
            self.h_evt = float(rg_.uniform(*DG_EVT)) / 1000.0
            self.r_evt = float(rg_.uniform(*DG_EVT_R))
        self._fs = {}
        if DAGGER and DG_FAIL:  # nvcomp-dgfail
            self.t_sw = 1e9
            rg_ = np.random.default_rng(int(script.seed) * 100043 + idx)
            self.t_rest, self.t_stall = float(rg_.uniform(*DG_FAIL)), float(rg_.uniform(*DG_STALL))

    def _dg_fail(self):
        """nvcomp-dgfail: a commanded vessel rests in a bad state, or is held in the air without moving."""
        if not DG_FAIL:
            return False
        hit = None
        for i, j in self.pairs:
            c, q = self.vessel(i)
            st = self._fs.setdefault(i, {"p": np.array(c, float), "still": 0.0})
            mv = float(np.linalg.norm(c - st["p"]))
            st["p"] = np.array(c, float)
            st["still"] = st["still"] + CTRL_DT if mv < 0.0003 else 0.0  # < 0.3 mm per control step (~9 mm/s)
            if hit is not None or self.placed(i, j):
                continue
            near = min(float(np.linalg.norm(self.kin[s_].fk(self.arm_x(s_))[0] - c)) for s_ in SIDES)
            tilt = float(tilt_of(q))
            moved = float(np.linalg.norm(c[:2] - np.array(self.start[i][:2], float)))
            if near > 0.12 and st["still"] >= self.t_rest and (tilt > 0.35 or c[2] > 0.02 or moved > 0.03):
                kind = "rest"
            elif c[2] > 0.05 and near < 0.08 and st["still"] >= self.t_stall:
                kind = "stall"
            else:
                continue
            hit = {"kind": kind, "obj": int(i), "tilt": round(tilt, 3), "z_mm": round(1000 * float(c[2]), 1), "moved_mm": round(1000 * moved, 1),
                   "near_mm": round(1000 * near, 1), "still_s": round(st["still"], 2)}
        if hit is None:
            return False
        self._evt = hit
        return True

    def _dg_evt(self):
        """nvcomp-dgevt: the policy carries a vessel just over a commanded vessel that rests in the same basket."""
        if not DG_EVT:
            return False
        for i, j in self.pairs:
            if self.placed(i, j):
                continue
            c, q = self.vessel(i)
            if c[2] < 0.05:
                continue
            for i2, j2 in self.pairs:
                if i2 == i or j2 != j or not self.placed(i2, j2):
                    continue
                c2, _ = self.vessel(i2)
                exy = float(np.hypot(c[0] - c2[0], c[1] - c2[1]))
                dz = float(c[2] - c2[2] - S.GEO[S.OBJ_TYPE[i2]]["h"] - 0.004)
                if exy < self.r_evt and 0.0 < dz < self.h_evt:
                    self._evt = {"obj": int(i), "low": int(i2), "exy_mm": round(1000 * exy, 1), "dz_mm": round(1000 * dz, 1),
                                 "h_mm": round(1000 * self.h_evt, 1), "r_mm": round(1000 * self.r_evt, 1), "tilt": round(float(tilt_of(q)), 3)}
                    return True
        return False

    def _takeover(self):
        """DAgger: hand both arms to fresh oracle runners (remaining tasks, measured state, coordinator state fresh)."""
        self.tk = True
        self.token, self.row_owner = None, None
        new = {}
        for s in SIDES:
            o, x = self.arms[s], self.arm_x(s)
            self.dd[s].ctrl[:] = [float(x[5]), float(o.grip_cmd)]
            a = ArmRunner(self, s)
            a.tasks = [(i, j) for (i, j) in o.tasks if not self.placed(i, j)]
            a.q_cmd, a.slide_cmd, a.grip_cmd = np.array(x[:5], float), float(x[5]), float(o.grip_cmd)
            a.boot = True
            new[s] = a
        self.arms = new
        self.diag["takeover"] = {"t": round(self.t, 2), "tasks": {s: list(a.tasks) for s, a in new.items()}}
        if DG_EVT or DG_FAIL:  # nvcomp-dgevt: the time limit of the oracle part counts from here
            self.t_sw = self.t
            self.diag["takeover"]["evt"] = self._evt

    def _released(self):
        """No gripper still at a commanded vessel: every tip > POL_FREE from every commanded vessel's opening."""
        g = S.GEO
        for i, _ in self.pairs:
            c, q = self.vessel(i)
            Rv = np.zeros(9)
            mujoco.mju_quat2Mat(Rv, q)
            top = c + Rv.reshape(3, 3)[:, 2] * g[S.OBJ_TYPE[i]]["h"]
            for s_ in SIDES:
                tip, _ = self.kin[s_].fk(self.arm_x(s_))
                if np.linalg.norm(tip - top) < POL_FREE:
                    return False
        return True

    def vessel(self, i):
        Sn = self.script.snap
        return Sn["obj_p"][self.row, i].copy(), Sn["obj_q"][self.row, i].copy()

    def arm_x(self, s):
        return self.script.snap["x"][s][self.row].copy()

    def pan_xy(self, s):
        return self.kin[s].km.pan(self.arm_x(s))

    def _diagnose(self):
        """Per episode: PRB hinge max |q| / |qd| per arm; first time each vessel moved > 2 cm (and both arms' phases);
        wrist camera per arm phase from the MEASURED pose: min 'up' (deg the camera side is raised) and max lens
        heading off forward (deg, > 90 = lens looking back at the arm), as planner.cam_angle judges them."""
        Sn, r, D = self.script.snap, self.row, self.diag
        if self.p0 is None:
            self.p0 = Sn["obj_p"][r, :, :2].copy()
        for s in SIDES:
            if s in Sn.get("hinge", {}):
                q, v = np.abs(Sn["hinge"][s][r]), np.abs(Sn["hinge_v"][s][r])
                D["hinge_q_max"][s] = np.round(np.maximum(D["hinge_q_max"].get(s, 0.0), q), 3).tolist()
                D["hinge_qd_max"][s] = np.round(np.maximum(D["hinge_qd_max"].get(s, 0.0), v), 1).tolist()
        d = np.linalg.norm(Sn["obj_p"][r, :, :2] - self.p0, axis=1)
        for i in np.nonzero(d > 0.02)[0]:
            if int(i) not in D["moved"]:
                D["moved"][int(i)] = {"t": round(self.t, 2), "cmd": int(i) in [o for o, _ in self.pairs],
                                      "phases": {s: f"{a.stage}/{a.phase}" for s, a in self.arms.items()}}
        if int(round(self.t / CTRL_DT)) % 3 == 0:
            for s, a in self.arms.items():
                if a.stage in ("idle", "parked") and a.phase in ("idle", "hold"):
                    continue
                x = self.arm_x(s)
                tip, Rk = self.kin[s].fk(x)
                up = math.degrees(math.asin(np.clip(Rk[2, 1], -1, 1)))
                ax = (Rk @ P.CAM_AXIS)[:2]
                to_arm = self.pan_xy(s) - tip[:2]
                fwd = math.degrees(math.acos(np.clip(-(ax @ to_arm) / (np.linalg.norm(ax) * np.linalg.norm(to_arm) + 1e-9), -1, 1)))
                c = D["cam"][s].setdefault(a.phase, [90.0, 0.0])
                c[0], c[1] = round(min(c[0], up), 1), round(max(c[1], fwd), 1)
                tc, _ = self.kin[s].fk(np.r_[a.q_cmd, a.slide_cmd])
                tk = D["track"][s].setdefault(a.phase, [0.0, 0.0])  # max tip error mm, max joint error rad
                tk[0] = round(max(tk[0], float(np.linalg.norm(tip - tc)) * 1000), 1)
                tk[1] = round(max(tk[1], float(np.abs(x[:5] - a.q_cmd).max())), 3)

    def step(self):
        for s in SIDES:
            self.kin[s].km.set_baskets(self.baskets)
        if POLICY and not self.tk:  # the policy set the commands (PolicyDriver.update); judge only
            self.t += CTRL_DT
            allp = all(self.placed(i, j) for i, j in self.pairs) and self._released()
            self.t_placed = self.t_placed + CTRL_DT if allp else 0.0
            if self.t_placed >= POL_HOLD and self.t_success is None:
                self.t_success = self.t
            if (self.t_success is not None and self.t >= self.t_success + POL_TAIL) or self.t >= POL_T:
                self.done = True
            elif DAGGER and self.t_success is None and (self.t >= self.t_sw or self._dg_evt() or self._dg_fail()):
                self._takeover()
            return
        self._diagnose()
        for a in self.arms.values():
            a.step(self.t)
        self.t += CTRL_DT
        t_end = self.t_sw + DG_TMAX if self.tk else EP_T
        if all(a.done for a in self.arms.values()) or self.t >= t_end:
            self.done = True

    def result(self, why=None):
        res = {"ep": self.idx, "pairs": self.pairs, "t": round(self.t, 2), "arms": {}}
        ok_all = True
        for s, a in self.arms.items():
            oks = [bool(self.placed(i, j)) for i, j in a.tasks]
            fails = list(a.fail)
            if why:
                fails.append(why)
            for (i, j), ok in zip(a.tasks, oks):  # final state of every failed task
                if not ok:
                    c, q = self.vessel(i)
                    bx, by, byaw = self.baskets[j]
                    cc, ss = math.cos(byaw), math.sin(byaw)
                    uu, vv = cc * (c[0] - bx) + ss * (c[1] - by), -ss * (c[0] - bx) + cc * (c[1] - by)
                    fails.append(f"final(obj={i},u={uu:+.3f},v={vv:+.3f},z={c[2]:.3f},tilt={tilt_of(q):.2f},"
                                 f"rack_d={np.linalg.norm(c[:2] - np.array(RACK_XY)):.3f},k={a.k}/{len(a.tasks)},stage={a.stage})")
            res["arms"][s] = {"tasks": a.tasks, "ok": oks, "fail": fails, "retries": a.retries, "t_done": a.t_done,
                              "picks": a.picks, "arrive": a.arrive, "trk": {k: round(v, 3) for k, v in a.track.items()}}
            ok_all &= all(oks)
        if self.tk:  # DAgger: the runners hold only the tasks left at the takeover - every commanded vessel must be in
            ok_all &= all(self.placed(i, j) for i, j in self.pairs) and self._released()
        res["ok"] = bool(ok_all) and not why
        res["minclr"] = round(float(getattr(self, "_minclr", 9.0)), 4)
        res["vmax"] = round(float(getattr(self, "_vmax", 0.0)), 2)
        res["ej"] = [getattr(self, "_ej", 0), getattr(self, "_ej_first", None)]
        res["clr_n"] = [getattr(self, "_n_clr", 0), getattr(self, "_n_contact", 0), getattr(self, "_n_near", 0)]
        res["mesh"] = [getattr(self, "_mc_n", 0), round(1000 * getattr(self, "_mc_pen", 0.0), 2)]  # samples, mm
        res["pol_shield"] = getattr(self, "_psh", 0)  # policy-shield yield steps
        res["aegis"] = [getattr(self, "_aeg", 0), getattr(self, "_aeg_fail", 0)]  # AEGIS active / failed-solve steps
        res["diag"] = self.diag
        return res


class ArmRunner(R.ArmRunner):
    """``run.ArmRunner`` unchanged; I/O: a per-arm stand-in ``ep.d`` (qpos = measured slide, ctrl = slide / gripper
    command) and diagnostics (grasp, hang on arrival, PRB blade hinge deflection)."""

    def __init__(self, ep, side):
        super().__init__(ep, side)
        self.slide_cmd, self.grip_cmd, self.phase = float(ep.dd[side].ctrl[0]), GRIP_OPEN, "idle"
        self.picks, self.arrive = [], []
        self.hinge_max = None

    def _gate(self, t):
        """Isaac drives lag the plan: hold the plan clock at the start of a GATES segment (hover before the descent,
        grasp pose before closing, aim pose before lowering, release pose before opening) until the measured joints are
        within GATE_TOL of it (at most GATE_MAX s). The plan itself is the MuJoCo one, unchanged."""
        pl = self.plan
        if pl is None or not GATES:
            return
        if getattr(self, "_gate_plan", None) is not pl:
            self._gate_plan, self._gate_done, self._gate_wait = pl, set(), 0.0
        tau, t0 = t - self.t0, 0.0
        for k, (name, T_, fn) in enumerate(pl.segs):
            if name in GATES and k not in self._gate_done and tau >= t0 and not getattr(fn, "_flow", False):
                # (_flow: a retimed segment entered while moving - nvcomp coord.retime; no stop at its start)
                err = float(np.abs(self.ep.arm_x(self.s)[:5] - fn(0.0)[:5]).max())
                settled = False
                if GATE_SETTLE > 0:  # nvcomp 11/26: the drives have a steady-state error > GATE_TOL (gravity vs PD):
                    # the gate ran into GATE_MAX at most stops - release once the error stops shrinking instead
                    h = self.__dict__.setdefault("_gate_hist", [])
                    if self._gate_wait == 0.0:
                        h.clear()
                    h.append((t, err))
                    old = [e for (tt, e) in h if tt <= t - GATE_SETTLE]
                    settled = bool(old) and old[-1] - err < GATE_SET_EPS
                if err > GATE_TOL and self._gate_wait < GATE_MAX and not settled:
                    self.t0 += t - self.t0 - t0  # plan clock back to the segment start
                    self._gate_wait += CTRL_DT
                    return
                self._gate_done.add(k)
                self.ep.diag["gate"].append({"arm": self.s, "seg": name, "t": round(t, 2), "wait": round(self._gate_wait, 2),
                                             "err": round(err, 4)})
                self._gate_wait = 0.0
            t0 += T_

    def step(self, t):
        if POLICY and not self.ep.tk:
            return
        ep = self.ep
        ep.d, ep.ids = ep.dd[self.s], ep.idss[self.s]
        ep.d.qpos[self.kin.qs] = ep.arm_x(self.s)[5]
        km = self.kin.km
        for i, a in enumerate(km.obj_q):  # vessel poses (desk frame) for planner.Kin.sync -> clearance to the others
            c, q = ep.vessel(i)
            ep.d.qpos[a:a + 3], ep.d.qpos[a + 3:a + 7] = c, q
        if getattr(self, "boot", False):  # DAgger takeover, first step: the policy left the task's vessel in the jaws
            # (lifted, at the tip) -> judge it as a finished pick, so the state machine plans the place from here
            self.boot = False
            if self.k < len(self.tasks):
                c, _ = ep.vessel(self.tasks[self.k][0])
                if c[2] > 0.03 and self._held(self.tasks[self.k][0], 0.05):
                    self.stage, self.plan, self.z_pick = "pick", None, 0.0
                    ep.diag["takeover"]["held"] = ep.diag["takeover"].get("held", []) + [self.s]
        self._gate(t)
        h = ep.script.snap.get("hinge", {}).get(self.s)
        if h is not None and self.stage in ("pick", "carry", "place") and self.plan is not None:
            nm = self.plan.at(t - self.t0)[0]
            if nm in ("close", "settle", "lift", "raise", "carry", "align", "lower"):
                v = np.abs(h[ep.row])
                self.hinge_max = v if self.hinge_max is None else np.maximum(self.hinge_max, v)
        stage0 = self.stage
        super().step(t)
        if stage0 == "pick" and self.stage != "pick" and self.picks and "held" not in self.picks[-1]:  # the grasp was judged this step
            pk = self.picks[-1]
            pk["held"] = self.stage == "carry" or self.stage == "wait_row"
            pk["grip_q"] = round(float(ep.script.snap["grip"][self.s][ep.row]), 3)
            if self.hinge_max is not None:
                pk["hinge_max"] = np.round(self.hinge_max, 3).tolist()
        self.slide_cmd, self.grip_cmd = float(ep.d.ctrl[0]), float(ep.d.ctrl[1])
        if self.plan is not None:
            self.phase = self.plan.at(t - self.t0)[0]

    def _plan_pick(self, t):
        super()._plan_pick(t)
        self.hinge_max = None
        i, _ = self.tasks[self.k]
        self.picks.append({"obj": i, "t": round(t, 2), "ik_mm": round(self.ik_err[0] * 1000, 1),
                           "ik_deg": round(math.degrees(self.ik_err[1]), 1)})

    def _plan_place_impl(self, t, arrive=False):
        super()._plan_place_impl(t, arrive)
        if arrive and self.stage == "place":
            i, _ = self.tasks[self.k]
            _, q = self.ep.vessel(i)
            info = {"obj": i, "grip_q": round(float(self.ep.script.snap["grip"][self.s][self.ep.row]), 3),
                    "hang_tilt": round(tilt_of(q), 3), "ik_mm": round(self.ik_err_place[0] * 1000, 1),
                    "ik_deg": round(math.degrees(self.ik_err_place[1]), 1)}
            if self.hinge_max is not None:
                info["hinge_max"] = np.round(self.hinge_max, 3).tolist()
            if getattr(self, "rack_bottom_err", None) is not None:
                info["rack_bottom_mm"] = round(self.rack_bottom_err * 1000, 1)
            self.arrive.append(info)


# ---------------------------------------------------------------- VLA dataset recording (V4_REC=1)
PHASES = ("idle", "hold", "prep", "approach", "descend", "close", "settle", "lift", "raise", "retract", "carry", "wait",
          "align", "lower", "open", "free", "drop", "up", "unhook", "park")
_PH = {k: i for i, k in enumerate(PHASES)}


class PolicyDriver:
    """V4_POLICY mode: batched pi0.5 queries (TCP client of sim/vla/serve_batch.py), chunk -> arm commands."""

    def __init__(self, script):
        import random

        from torchvision.io import decode_jpeg, encode_jpeg

        from . import vla_record as VR
        from .vla_eval import Client

        self.VR, self.sc = VR, script
        host, port = POLICY.rsplit(":", 1)
        self.cli = Client(host, int(port))
        self.enc, self.dec = encode_jpeg, decode_jpeg
        self.q = int(_f("WX_VLA_JPEG_Q", 88))
        self.st = {}
        n = script.n
        self.chunk, self.k, self.prompt = [None] * n, [0] * n, [""] * n
        self.rng = random.Random(int(script.seed) * 1009 + 17)
        self.ms = []
        self.tr = {}
        self.aeg = None
        if AEGIS:
            from .aegis_arm import Aegis  # noqa: PLC0415
            self.aeg = Aegis(script)
        # V4_POLVID=N (11/26 user: "錄影片給我看實際相機看到了什麼"): for envs r < N record the exact policy inputs
        # (JPEG round trip, as sent to the server) every 2nd control step -> <out>/inputs/ep<idx>_<ok|fail>.mp4
        self.vid_n = int(_f("V4_POLVID", 0))
        self.g, self.events = 0, []  # V4_RL: global control-step counter, finished episodes since the last query
        self.vid = {}
        if self.vid_n:
            os.makedirs(os.path.join(script.out, "inputs"), exist_ok=True)
        print(f"V4_POLICY server {POLICY}: {self.cli.call({'ping': 1})}, K={POL_K}, T={POL_T}s, hold {POL_HOLD}s", flush=True)

    def _vid_frame(self, top, wl, wr):
        """top (180, 320, 3), wrists (168, 224, 3) uint8 -> 1100 x 450 panel: D435 x2.5 | wrist L over wrist R."""
        def rs(a, w, h):
            t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()
            return torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0] \
                .permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
        if abs(top.shape[1] / top.shape[0] - 16 / 9) > 0.05:  # nvcomp-hires: letterbox a non-16:9 top into 800 x 450
            w2_ = min(800, int(round(450 * top.shape[1] / top.shape[0])) // 2 * 2)
            pan_ = np.zeros((450, 800, 3), np.uint8)
            pan_[:, (800 - w2_) // 2:(800 - w2_) // 2 + w2_] = rs(top, w2_, 450)
            rs0_ = rs
            rs = lambda a, w, h: pan_ if a is top else rs0_(a, w, h)  # noqa: E731
        img = np.concatenate((rs(top, 800, 450), np.concatenate((rs(wl, 300, 225), rs(wr, 300, 225)), 0)), 1)
        try:
            import cv2  # noqa: PLC0415
            for txt, xy in (("D435 (top)", (8, 22)), ("wrist L", (808, 22)), ("wrist R", (808, 247))):
                cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        except Exception:  # noqa: BLE001
            pass
        return img

    def finish(self, r, idx, ok):
        tr_ = self.tr.pop(r, None) if TRACE else None
        if tr_:
            os.makedirs(os.path.join(self.sc.out, "trace"), exist_ok=True)
            np.save(os.path.join(self.sc.out, "trace", f"ep{idx:03d}.npy"), np.stack(tr_))
        fr = self.vid.pop(r, None)
        if not fr:
            return
        path = os.path.join(self.sc.out, "inputs", f"ep{idx:03d}_{'ok' if ok else 'fail'}.mp4")
        try:
            import imageio.v2 as iio  # noqa: PLC0415

            iio.mimwrite(path, fr, fps=15, codec="libx264", quality=7)
            print(f"V4_POLVID {path} {len(fr)} frames", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"V4_POLVID mp4 failed ({e})", flush=True)

    def new_episodes(self, lays):
        for r, idx, L in lays:  # the recorder's instruction (VlaRec.new_episodes)
            loc, level = [-1] * 6, [0] * 6
            for k_, (i, jb) in enumerate(L.presorted):
                loc[i] = jb
                level[i] = sum(1 for i2, j2 in L.presorted[:k_] if j2 == jb and S.OBJ_TYPE[i2] == S.OBJ_TYPE[i])
            cmd = [[i, j, 1] for i, j in L.pairs] + [[0, 0, 0]] * (2 - len(L.pairs))
            self.prompt[r], _ = self.VR.instruction(cmd, loc, level, self.rng)
            self.chunk[r], self.k[r] = None, 0
            print(f"V4_POLICY env {r} ep {idx}: {self.prompt[r]!r}", flush=True)

    def _jpeg(self, x):  # (B, 3, H, W) uint8 -> JPEG round trip as recorded -> (B, H, W, 3) numpy
        x = x.cpu()
        return torch.stack(self.dec(self.enc(list(x), quality=self.q))).permute(0, 2, 3, 1).numpy()

    def update(self, rows):
        if RL:
            need = list(rows) if self.g % POL_K == 0 else []
            self.g += 1
        else:
            need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]
        if need:
            top, x = self.VR.obs_images(self.sc.env, self.st, False)
            if os.environ.get("V4_POL_TOPLO") == "1":  # nvcomp-hires: a 224 px student gets the old whole frame
                top = self.st["top_lo"]
            Sn = self.sc.snap
            state = np.stack([np.r_[Sn["x"]["L"][r][:5], Sn["grip"]["L"][r], Sn["x"]["R"][r][:5], Sn["grip"]["R"][r],
                                    Sn["x"]["L"][r][5], Sn["x"]["R"][r][5]] for r in need]).astype(np.float32)
            t0 = time.time()
            req = {"top": self._jpeg(top[need]), "wrist_left": self._jpeg(x[need, 0]),
                   "wrist_right": self._jpeg(x[need, 1]), "state": state,
                   "prompt": [self.prompt[r] for r in need]}
            if RL:
                req["rows"], req["events"], self.events = list(need), self.events, []
            rep = self.cli.call(req)
            self.ms.append(1000 * (time.time() - t0))
            for j, r in enumerate(need):
                self.chunk[r], self.k[r] = np.asarray(rep["actions"][j], np.float32), 0
        vr = [r for r in rows if r < self.vid_n and self.sc.eps[r].t >= 0.15] if self.vid_n and self.sc.steps % 2 == 0 else []
        if vr:
            top, x = self.VR.obs_images(self.sc.env, self.st, False)
            if os.environ.get("V4_POL_TOPLO") == "1":  # nvcomp-hires: a 224 px student gets the old whole frame
                top = self.st["top_lo"]
            T_, L_, R_ = self._jpeg(top[vr]), self._jpeg(x[vr, 0]), self._jpeg(x[vr, 1])
            for j, r in enumerate(vr):
                self.vid.setdefault(r, []).append(self._vid_frame(T_[j], L_[j], R_[j]))
        for r in rows:
            c = self.chunk[r]
            if c is None:  # V4_RL: fresh episode between two lockstep boundaries -> hold the start pose
                continue
            a = c[min(self.k[r], len(c) - 1)]
            raw_ = np.array(a, np.float32)
            if self.aeg is not None:
                a = self.aeg.filter(r, a)
            if TRACE:
                Sn_ = self.sc.snap
                self.tr.setdefault(r, []).append(np.r_[self.sc.eps[r].t, raw_[:14], np.asarray(a, np.float32)[:14],
                    Sn_["x"]["L"][r][:6], Sn_["grip"]["L"][r], Sn_["x"]["R"][r][:6], Sn_["grip"]["R"][r]].astype(np.float32))
            frz = self._shield(r, c) if POL_SHIELD else ()
            self.k[r] += 1
            for s_, o, si in (("L", 0, 12), ("R", 6, 13)):
                arm = self.sc.eps[r].arms[s_]
                if s_ in frz:  # yield: hold the measured pose (jaw command unchanged) until the predicted contact clears
                    x_ = self.sc.snap["x"][s_][r]
                    arm.q_cmd, arm.slide_cmd = np.array(x_[:5], np.float64), float(x_[5])
                    arm.phase = "policy_yield"
                    continue
                arm.q_cmd = a[o:o + 5].astype(np.float64)
                arm.grip_cmd = float(a[o + 5])
                arm.slide_cmd = float(np.clip(a[si], -S.SLIDE_MAX, S.SLIDE_MAX))
                arm.phase = "policy"

    def _shield(self, r, c):
        """nvcomp 11/26 runtime safety filter on the policy (V4_POL_SHIELD=1, deployable: joint states only): the chunk's
        command V4_POL_SH_LA steps ahead of BOTH arms is checked on the real meshes; on a predicted L-R contact the arm
        whose own advance causes it (the other one held where it is now) yields this step; if each alone is fine, the
        arm not holding a vessel / further from its place yields (R on a tie)."""
        # v2 (ft3sh: one frozen arm still let the other drive in, then they stayed in contact for seconds): options
        # move both / hold L / hold R / hold both, each checked at several look-ahead points; the first contact-free one
        # wins; if none is (already touching), the one with the smallest worst penetration (lets them separate).
        ep, Sn = self.sc.eps[r], self.sc.snap
        cur = {s_: (Sn["x"][s_][r], float(Sn["grip"][s_][r])) for s_ in SIDES}
        futs = []
        for d_ in sorted({max(1, POL_SH_LA // 3), max(1, 2 * POL_SH_LA // 3), POL_SH_LA}):
            la = c[min(self.k[r] + d_, len(c) - 1)]
            futs.append({s_: (np.r_[la[o:o + 5], np.clip(la[si], -S.SLIDE_MAX, S.SLIDE_MAX)], float(la[o + 5]))
                         for s_, o, si in (("L", 0, 12), ("R", 6, 13))})

        def worst(hold):
            n_, p_ = 0, 0.0
            for f in futs:
                n1, p1 = pair_contact(ep, {s_: (cur[s_] if s_ in hold else f[s_]) for s_ in SIDES})
                n_, p_ = n_ + n1, max(p_, p1)
            return n_, p_

        if worst(())[0] == 0:
            return ()
        best = None
        for hold in (("R",), ("L",), ("L", "R")):
            n_, p_ = worst(hold)
            if n_ == 0:
                best = (hold, 0.0)
                break
            if best is None or p_ < best[1]:
                best = (hold, p_)
        if best[1] > 0:  # nothing is contact-free: compare with moving both (it may be the one that separates them)
            n0, p0 = worst(())
            if p0 < best[1]:
                best = ((), p0)
        ep._psh = getattr(ep, "_psh", 0) + 1
        return best[0]


class VlaRec:
    """Training episodes in the vla_record / mj_replay npz format (gcp/vm_vla_convert*.sh -> sim/vla/convert_to_lerobot.py):
    ``WX_VLA_DIR/ep_<tag>_<k>.npz`` with jpeg_top (D435, 320 x 180) / jpeg_wl / jpeg_wr (OV9732 lens remap, 224 x 168)
    from ``vla_record.obs_images`` (same lens grid + per-episode appearance aug), and per control step (30 Hz):
      state        12: left (pan, lift, elbow, wrist_flex, wrist_roll [MuJoCo sim2real convention], gripper), right same
      state_slide  2: measured slide carriage position per arm (m, robot +x: left env +y, right env -y)
      action       12: the planner's commanded joints (same order / convention), gripper = commanded jaw angle
      slide        2: commanded slide position per arm
      action_env   12: the raw env action sent (relative arm deltas / binary gripper, WX_ARM_ACTION_SCALE)
      perturbed    True on the frames of a deliberately offset grasp attempt that missed (MJ_PERTURB, batch 3: its
                   labels aim off the vessel - drop them, convert_to_lerobot --drop-perturbed splits there); the
                   open-up and regrasp that follow are the recovery (normal labels). phase (T, 2) int8 = PHASES index
    Instruction: ``vla_record.instruction`` from the episode's pairs (presorted vessels give loc / level, so stacking is
    phrased "on top of the ..."). Saved: successful episodes, plus a fraction WX_VLA_P_FAIL_SAVE (default 0) of the
    failed ones with meta failure="failed". The first WX_VLA_SAMPLES saved episodes also as mp4 in WX_VLA_SAMPLE_DIR.
    The process exits after WX_VLA_EPISODES saved episodes."""

    def __init__(self, script):
        import random

        from . import vla_record as VR
        from . import wx_real as WR

        self.VR, self.script = VR, script
        env = script.env
        n, dev = env.num_envs, env.device
        self.out = os.path.expanduser(os.environ.get("WX_VLA_DIR", "~/wx/vla_v4"))
        self.sdir = os.path.expanduser(os.environ.get("WX_VLA_SAMPLE_DIR", os.path.join(self.out, "samples")))
        os.makedirs(self.out, exist_ok=True)
        os.makedirs(self.sdir, exist_ok=True)
        self.tag = os.environ.get("WX_VLA_TAG", "0")
        self.target = int(_f("WX_VLA_EPISODES", 200))
        self.n_samples = int(_f("WX_VLA_SAMPLES", 3))
        self.p_fail = _f("WX_VLA_P_FAIL_SAVE", 0.0)
        self.q = int(_f("WX_VLA_JPEG_Q", 88))
        self.aug = os.environ.get("WX_VLA_AUG", "1") == "1"
        self.rng = random.Random(int(script.seed) * 1009 + 17 + int(sum(map(ord, self.tag if hasattr(self, "tag") else ""))))
        self.st = {}
        if self.aug:
            self.st["taug"] = WR.TopAug(n, dev, jpeg_on=False, scale=_f("WX_VLA_AUG_TOP", 1.0))
            self.st["waug"] = WR.TopAug(2 * n, dev, motion_blur=True, jpeg_on=False, scale=_f("WX_VLA_AUG_WRIST", 0.8))
        self.buf = {}
        self.saved = self.failed = self.samples = 0
        self.k = 0
        print(f"V4_REC recording to {self.out}: {self.target} episodes (tag {self.tag}), fail-save fraction {self.p_fail}, "
              f"aug={self.aug}", flush=True)

    def new_episodes(self, lays):
        dev = self.script.dev
        if not lays:
            return
        ids = torch.tensor([r for r, _, _ in lays], device=dev, dtype=torch.long)
        if self.aug:
            self.st["taug"].reset(ids)
            self.st["waug"].reset(torch.stack((2 * ids, 2 * ids + 1), -1).reshape(-1))
        for r, idx, L in lays:
            loc, level = [-1] * 6, [0] * 6
            for k_, (i, jb) in enumerate(L.presorted):
                loc[i] = jb
                level[i] = sum(1 for i2, j2 in L.presorted[:k_] if j2 == jb and S.OBJ_TYPE[i2] == S.OBJ_TYPE[i])
            cmd = [[i, j, 1] for i, j in L.pairs] + [[0, 0, 0]] * (2 - len(L.pairs))
            txt, pairs = self.VR.instruction(cmd, loc, level, self.rng)
            canon, _ = self.VR.instruction(cmd, loc, level, self.rng, canonical=True)
            self.buf[r] = {"top": [], "wl": [], "wr": [], "state": [], "state_slide": [], "action": [], "slide": [],
                           "action_env": [], "phase": [], "pert": [], "arms": None, "task": txt, "task_canonical": canon, "pairs": pairs, "idx": idx}

    def record(self, rows_active, act_env):
        """One control step: images of every env (the state before this step's action) + state / command."""
        from torchvision.io import encode_jpeg

        sc = self.script
        top, x = self.VR.obs_images(sc.env, self.st, self.aug)
        jt = encode_jpeg(list(top), quality=self.q)
        jl = encode_jpeg(list(x[:, 0]), quality=self.q)
        jr = encode_jpeg(list(x[:, 1]), quality=self.q)
        for r in rows_active:
            b, ep = self.buf.get(r), sc.eps[r]
            if b is None or ep is None or (DAGGER and not ep.tk):  # DAgger: only the oracle's takeover is a label
                continue
            xs = {s_: sc.snap["x"][s_][r] for s_ in SIDES}
            b["top"].append(jt[r].cpu().numpy().tobytes())
            b["wl"].append(jl[r].cpu().numpy().tobytes())
            b["wr"].append(jr[r].cpu().numpy().tobytes())
            b["state"].append(np.r_[xs["L"][:5], sc.snap["grip"]["L"][r], xs["R"][:5], sc.snap["grip"]["R"][r]])
            b["state_slide"].append(np.r_[xs["L"][5], xs["R"][5]])
            aL, aR = ep.arms["L"], ep.arms["R"]
            b["action"].append(np.r_[aL.q_cmd, aL.grip_cmd, aR.q_cmd, aR.grip_cmd])
            b["slide"].append(np.r_[aL.slide_cmd, aR.slide_cmd])
            b["action_env"].append(act_env[r].copy())
            b["phase"].append([_PH.get(aL.phase, len(PHASES)), _PH.get(aR.phase, len(PHASES))])
            b["pert"].append([aL.pert_id, aR.pert_id])
            b["arms"] = ep.arms
        self.k += 1

    def finish(self, r, res):
        b = self.buf.pop(r, None)
        if b is None:
            return
        ok = bool(res["ok"])
        if (not ok and os.environ.get("V4_REC_ALL") != "1") or len(b["state"]) < 10:
            self.failed += 1
            if not (len(b["state"]) >= 10 and self.rng.random() < self.p_fail):
                return
        k = self.saved
        pid = np.array(b["pert"], np.int32).reshape(-1, 2)
        pert = np.zeros(len(pid), bool)
        if b["arms"] is not None:
            for a_, s_ in enumerate(SIDES):
                ok_ids = b["arms"][s_].pert_ok
                pert |= (pid[:, a_] > 0) & ~np.isin(pid[:, a_], list(ok_ids))
        meta = {"task": b["task"], "task_canonical": b["task_canonical"], "pairs": b["pairs"],
                "failure": ("recovery" if pert.any() else "none") if ok else "failed",
                "perturbed_frames": int(pert.sum()), "slide0": [float(v) for v in getattr(self.script, "slide0", np.zeros((1, 2)))[r]], "ok": ok, "source": "isaac_v4", "fps": 30, "tag": self.tag,
                "seed": os.environ.get("SEED"), "layout_seed": self.script.seed, "episode": b["idx"], "rack": self.script.rack,
                "palette": os.environ.get("BITIDY_CB_PALETTE"), "gripper": os.environ.get("WX_GRIPPER", "stock"),
                "finray_prb": os.environ.get("WX_FINRAY_PRB", "0"), "slide_axis": "robot +x (left: env +y, right: env -y)",
                "joint_convention": "mujoco sim2real so101_new_calib (q_isaac = q_mujoco - DQ)",
                "dq_rad": DQ.tolist(), "phase_names": list(PHASES), "planner": "sim/mj (imported)",
                "result": {s_: {"ok": v["ok"], "fail": v["fail"][:4]} for s_, v in res["arms"].items()},
                "takeover": res.get("diag", {}).get("takeover") if isinstance(res.get("diag"), dict) else None}
        np.savez(os.path.join(self.out, f"ep_{self.tag}_{k:05d}.npz"),
                 jpeg_top=np.array(b["top"], dtype=object), jpeg_wl=np.array(b["wl"], dtype=object),
                 jpeg_wr=np.array(b["wr"], dtype=object), state=np.array(b["state"], np.float32),
                 state_slide=np.array(b["state_slide"], np.float32), action=np.array(b["action"], np.float32),
                 slide=np.array(b["slide"], np.float32), action_env=np.array(b["action_env"], np.float32),
                 perturbed=pert, phase=np.array(b["phase"], np.int8), meta=json.dumps(meta))
        self.saved += 1
        if ok and self.samples < self.n_samples:
            self.samples += 1
            self._clip(b, os.path.join(self.sdir, f"sample_{self.tag}_{k:05d}.mp4"), meta)
        if self.saved % 20 == 0 or self.saved >= self.target:
            print(f"V4_REC saved={self.saved} failed={self.failed} steps={self.k} last_len={len(b['state'])} "
                  f"task={b['task']!r}", flush=True)
        if self.saved >= self.target:
            print(f"WX_VLA_DONE saved={self.saved} failed={self.failed}", flush=True)
            self.script._summary(final=True)
            os._exit(0)

    def _clip(self, b, path, meta):
        import io

        import imageio
        from PIL import Image, ImageDraw

        TW, WW = self.VR.TOP_WH, self.VR.WR_WH
        H, W = max(TW[1] + 30, WW[1]), TW[0] + 2 * WW[0]
        vw = imageio.get_writer(path, fps=30, codec="libx264", quality=7, macro_block_size=1)
        for i in range(len(b["top"])):
            canvas = Image.new("RGB", (W, H))
            canvas.paste(Image.open(io.BytesIO(b["top"][i])), (0, 0))
            canvas.paste(Image.open(io.BytesIO(b["wl"][i])), (TW[0], 0))
            canvas.paste(Image.open(io.BytesIO(b["wr"][i])), (TW[0] + WW[0], 0))
            d = ImageDraw.Draw(canvas)
            d.text((4, TW[1] + 4), meta["task"][:120], fill=(255, 255, 255))
            d.text((TW[0] + 4, WW[1] + 4), f"t={i / 30:5.1f}s", fill=(200, 200, 200))
            vw.append_data(np.asarray(canvas))
        vw.close()
        print(f"V4_REC sample clip {path}", flush=True)


# ---------------------------------------------------------------- Isaac driver
def _xyzw_to_wxyz(q):
    return np.concatenate((q[..., 3:4], q[..., :3]), -1)


class CupBasketScriptV4:
    """Runs one ``Episode`` per env, back to back (own layout / reset writes), until V4_EPISODES episodes are judged."""

    def __init__(self, env):
        self.env = env
        n, dev = env.num_envs, env.device
        self.n, self.dev = n, dev
        if not (T.SLIDE and T.SLIDE_JOINT):
            raise RuntimeError("oracle V4 needs BITIDY_CB_SLIDE=1 BITIDY_CB_SLIDE_JOINT=1")
        self.rack = os.environ.get("V4_RACK", "1" if T.RACK else "0") == "1"
        if self.rack != T.RACK:
            raise RuntimeError("V4_RACK must match BITIDY_CB_RACK")
        self.seed = int(os.environ.get("V4_SEED", os.environ.get("SEED", "1")))
        self.REC = os.environ.get("V4_REC", "0") == "1"
        self.target = int(_f("V4_EPISODES", 64))
        lst = os.environ.get("V4_EP_LIST", "")  # explicit episode indices (clip runs); default 0 .. V4_EPISODES - 1
        self.ep_list = [int(v) for v in lst.replace(",", " ").split()] if lst else list(range(self.target))
        self.target = len(self.ep_list)
        self.wanted = set(self.ep_list)
        if self.REC and not lst:  # recording: episode index 0, 1, 2, ... until WX_VLA_EPISODES are saved
            self.ep_list, self.wanted, self.target = None, None, 10 ** 9
        self.out = os.environ.get("V4_OUT", r"E:\so101_sim_runs\v4\dev")
        os.makedirs(self.out, exist_ok=True)
        self.scale = float(os.environ.get("WX_ARM_ACTION_SCALE", "0.033"))
        self.KI, self.I_MAX, self.FF, self.VFF = _f("V4_KI", 0.03), _f("V4_I_MAX", 0.04), _f("V4_FF", 1.0), _f("V4_VFF", 1.0)
        self.debug = os.environ.get("V4_DEBUG", "0") == "1"
        st = T._state(env)
        sp = st["stage_pose"].cpu().numpy()  # (n, 2, 3) env frame
        if np.abs(sp - sp[:1]).max() > 1e-5:
            raise RuntimeError("V4 assumes the same stage poses in every env (set BASE_JITTER/YAW/BACK/SIDE = 0)")
        self.robots = [env.scene[a] for a in ARMS]
        self.jid = [r.find_joints(list(base.ARM_JOINTS), preserve_order=True)[0] for r in self.robots]
        self.gid = [r.find_joints(["gripper"])[0][0] for r in self.robots]
        self.sid = [r.find_joints(["slide"])[0][0] for r in self.robots]
        hn = [f"{j}_hinge{i}" for j in ("fixed", "moving") for i in range(4)]
        self.hid = []
        for r in self.robots:  # by name: the PRB articulation has 8 extra joints
            try:
                self.hid.append(r.find_joints(hn, preserve_order=True)[0])
            except Exception:  # noqa: BLE001
                self.hid.append([])
        lim = self.robots[0].data.joint_pos_limits
        lim = (lim.torch if hasattr(lim, "torch") else lim)[0, self.gid[0]].tolist()
        print(f"V4_JOINTS {self.robots[0].joint_names} hinge_ids={self.hid[0]} gripper_limits={[round(v, 4) for v in lim]}", flush=True)
        if os.environ.get("V4_GRIP_LO"):  # the Isaac gripper stops at -0.22 rad; the Fin-Ray blades only meet at ~-0.30
            for a, r in enumerate(self.robots):  # (MuJoCo PRB opened its range to -0.35, scene._prb_robot_spec)
                L = r.data.joint_pos_limits
                L = (L.torch if hasattr(L, "torch") else L)[:, self.gid[a]].clone()
                L[:, 0] = _f("V4_GRIP_LO", -0.35)
                r.write_joint_position_limit_to_sim_index(limits=L.view(n, 1, 2).contiguous(), joint_ids=[self.gid[a]])
            L = self.robots[0].data.joint_pos_limits
            print(f"V4_GRIP_LO gripper limits now {[round(v, 4) for v in (L.torch if hasattr(L, 'torch') else L)[0, self.gid[0]].tolist()]}", flush=True)
        self.bid_grip = [r.find_bodies("gripper")[0][0] for r in self.robots]
        self.bid_sh = [r.find_bodies("shoulder")[0][0] for r in self.robots]
        root_z = T.SLIDE_DZ - T.TABLE_TOP
        # DY: mean pan-axis y (env frame) at q = 0 -> desk frame has both pan lines on y = 0 (MuJoCo replica)
        km0 = [KinModel(SIDES[a], (sp[0, a, 0], sp[0, a, 1]), sp[0, a, 2], root_z) for a in range(2)]
        pans = [km0[a].pan(np.zeros(6)) for a in range(2)]
        self.DY = 0.5 * (pans[0][1] + pans[1][1])
        self.km = [KinModel(SIDES[a], (sp[0, a, 0], sp[0, a, 1] - self.DY), sp[0, a, 2], root_z, rack=self.rack) for a in range(2)]
        print(f"V4_SPEED {SPEED} V_JOINT={P.V_JOINT} V_CART={P.V_CART} V_CARRY={P.V_CARRY} gates={GATES} tol={GATE_TOL} "
              f"max={GATE_MAX} planner: CAM_UP_MIN={P.CAM_UP_MIN} ROLL={P.ROLL_CENTER}+-{P.ROLL_HALF} LEANS={[round(math.degrees(v)) for v in P.LEANS]} "
              f"REACH_PREF={R.REACH_PREF} RETRACT={R.RETRACT} CURVE_BULGE={getattr(R, 'CURVE_BULGE', None)} PREP={R.PREP} "
              f"RACK_TILT={R.RACK_TILT} RACK_REL_Z={R.RACK_REL_Z} OPEN_T={R.OPEN_T} STACK_UP={R.STACK_UP}", flush=True)
        print(f"V4_PLANNER prb={PRB} fix_tip={FIX_TIP.tolist()} pinch={PINCH} grip=({GRIP_OPEN},{P.GRIP_CLOSED}) "
              f"pads={self.km[0].n_pad} geom={GEOM_JSON} rand_row={R.RAND_ROW} rand_base={R.RAND_BASE} rand_phys={R.RAND_PHYS} "
              f"planner={P.__file__} "
              f"finray={os.environ.get('WX_GRIPPER', 'stock')} prb_isaac={os.environ.get('WX_FINRAY_PRB', '0')}", flush=True)
        # continuous gripper targets (open 0.40 / closed -0.35, quintic close, slow open): patch the binary gripper
        # action terms of THIS env (process_actions -> per-env target from the oracle)
        self.grip_t = torch.full((n, 2), GRIP_OPEN, device=dev)
        for a, name in enumerate(("left_gripper", "right_gripper")):
            term = env.action_manager.get_term(name)
            orig = term.process_actions

            def pa(actions, term=term, orig=orig, a=a):
                orig(actions)
                term._processed_actions[:] = self.grip_t[:, a:a + 1].to(term._processed_actions.dtype)

            term.process_actions = pa
        self.kin = {s: Kin(self.km[a], s) for a, s in enumerate(SIDES)}
        pan_desk = [self.km[a].pan(np.zeros(6)) for a in range(2)]
        print(f"V4_INIT n={n} DY={self.DY:.4f} pans(desk)={[np.round(p, 4).tolist() for p in pan_desk]} (MuJoCo {S.PAN_X}, 0) "
              f"scale={self.scale} rack={self.rack} seed={self.seed} target={self.target} out={self.out}", flush=True)
        if self.rack:
            rk = np.array(T.RACK_XY) - np.array([0.0, self.DY])
            print(f"V4_RACK isaac rack (desk frame) {np.round(rk, 4).tolist()} vs MuJoCo {RACK_XY} yaw={T.RACK_YAW:.3f}", flush=True)
            if np.abs(rk - np.array(RACK_XY)).max() > 0.003 or abs(T.RACK_YAW) > 1e-3:
                raise RuntimeError(f"set BITIDY_CB_RACK_XY={RACK_XY[0]},{RACK_XY[1] + self.DY:.4f} BITIDY_CB_RACK_YAW=0")
        self.kp = None
        self.I = np.zeros((n, 2, 5))
        self.eps: list = [None] * n
        self.next_idx = 0
        self.results: dict = {}
        self.t_start = time.time()
        self.steps = 0
        self.fk_checked = False
        self.snap = {}
        self.pending = list(range(n))  # envs that need a new episode
        self.video = None
        self.rec = None
        self.pol = None
        if os.environ.get("V4_VIDEO", "0") == "1" and ("view_cam" in env.scene.keys() or "top_cam" in env.scene.keys()):
            self.video = {"envs": int(_f("V4_VIDEO_ENVS", 4)), "frames": {}, "ok_kept": 0, "ok_max": int(_f("V4_VIDEO_OK", 3))}
            os.makedirs(os.path.join(self.out, "clips"), exist_ok=True)

    # ------------------------------------------------------------ state
    def _snapshot(self):
        env = self.env
        o = env.scene.env_origins
        p = T.objs_pos(env).cpu().numpy().astype(np.float64)
        p[..., 1] -= self.DY
        p[..., 2] -= T.TABLE_TOP
        q = _xyzw_to_wxyz(T.objs_quat(env).cpu().numpy().astype(np.float64))
        x, qi, gq, hq, hv = {}, {}, {}, {}, {}
        for a, s in enumerate(SIDES):
            jp = self.robots[a].data.joint_pos.torch
            arm = jp[:, self.jid[a]].cpu().numpy().astype(np.float64)
            sl = jp[:, self.sid[a]].cpu().numpy().astype(np.float64)
            qi[s] = arm
            x[s] = np.concatenate((arm + DQ, sl[:, None]), -1)
            gq[s] = jp[:, self.gid[a]].cpu().numpy().astype(np.float64)
            if self.hid[a]:  # PRB blade hinges (WX_FINRAY_PRB=1): fixed0..3, moving0..3
                hq[s] = jp[:, self.hid[a]].cpu().numpy().astype(np.float64)
                hv[s] = self.robots[a].data.joint_vel.torch[:, self.hid[a]].cpu().numpy().astype(np.float64)
        self.snap = {"obj_p": p, "obj_q": q, "x": x, "q_isaac": qi, "grip": gq, "hinge": hq, "hinge_v": hv}
        if self.kp is None:
            self.kp = [self.robots[a].data.joint_stiffness.torch[:, self.jid[a]].cpu().numpy() for a in range(2)]
            self.kd = [self.robots[a].data.joint_damping.torch[:, self.jid[a]].cpu().numpy() for a in range(2)]
            print(f"V4_KP left={np.round(self.kp[0][0], 2).tolist()} right={np.round(self.kp[1][0], 2).tolist()} "
                  f"KD left={np.round(self.kd[0][0], 3).tolist()} grip kp/kd="
                  f"{float(self.robots[0].data.joint_stiffness.torch[0, self.gid[0]]):.3f}/"
                  f"{float(self.robots[0].data.joint_damping.torch[0, self.gid[0]]):.4f}", flush=True)

    def _fk_check(self):
        """Isaac gripper body vs the MuJoCo kin model at the measured joints (desk frame)."""
        env = self.env
        o = env.scene.env_origins
        errs, rots, ups = [], [], []
        for a, s in enumerate(SIDES):
            bp = (self.robots[a].data.body_pos_w.torch[:, self.bid_grip[a]] - o).cpu().numpy()
            bp[:, 1] -= self.DY
            bp[:, 2] -= T.TABLE_TOP
            k = self.kin[s]
            for r in range(min(4, self.n)):
                x = self.snap["x"][s][r]
                k.fk(x)
                pm = k.d.xpos[self.km[a].gripper]
                errs.append(float(np.linalg.norm(pm - bp[r])))
                qi = self.robots[a].data.body_quat_w.torch[r, self.bid_grip[a]].cpu().numpy().astype(np.float64)  # xyzw
                Ri = np.zeros(9)
                mujoco.mju_quat2Mat(Ri, np.r_[qi[3], qi[:3]])
                Ri = Ri.reshape(3, 3)
                Rm = k.d.xmat[self.km[a].gripper].reshape(3, 3)
                rots.append(np.degrees(P.rot_err(Rm, Ri)))  # Isaac gripper link in the MuJoCo gripper frame
                ups.append((math.degrees(math.asin(np.clip(Rm[2, 1], -1, 1))), math.degrees(math.asin(np.clip(Ri[2, 1], -1, 1)))))
        rots = np.array(rots)
        print(f"V4_FKCHECK step={self.steps} gripper body Isaac vs MuJoCo kin: max {max(errs) * 1000:.2f} mm; rotation "
              f"Isaac link vs MuJoCo frame (deg, axis-angle) {np.round(rots, 2).tolist()}; camera-side up (MuJoCo, Isaac) deg "
              f"{[tuple(round(v, 1) for v in u) for u in ups]}", flush=True)

    # ------------------------------------------------------------ episodes
    def _start(self, rows):
        """Layout + reset writes for the envs ``rows`` (one new episode each)."""
        env, dev = self.env, self.dev
        if not rows:
            return
        lays = []
        for r in rows:
            while True:  # nvcomp 11/27: V4_TWO_ONLY=1 skips layouts whose vessels are all on one side (one arm only)
                idx = self.ep_list[self.next_idx] if self.ep_list is not None else self.next_idx
                self.next_idx += 1
                lay = make_layout(self.seed, idx, self.rack)
                if os.environ.get("V4_TWO_ONLY", "0") != "1" or self.ep_list is not None:
                    break
                mid = 0.5 * (lay.pan[0][0] + lay.pan[1][0])
                if len({lay.start[i][0] < mid for i, _ in lay.pairs}) == 2:
                    break
            lays.append((r, idx, lay))
        ids = torch.tensor([r for r, _, _ in lays], device=dev, dtype=torch.long)
        origins = env.scene.env_origins[ids]
        m = len(lays)
        zeros = torch.zeros((m, 6), device=dev)
        for j in range(3):
            pose = torch.zeros((m, 7), device=dev)
            for k, (_, _, L) in enumerate(lays):
                bx, by, byaw = L.baskets[j]
                pose[k, :3] = torch.tensor([bx, by + self.DY, T.TABLE_TOP])
                pose[k, 5], pose[k, 6] = math.sin(byaw / 2), math.cos(byaw / 2)
            pose[:, :3] += origins
            env.scene[f"basket{j}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene[f"basket{j}"].write_root_velocity_to_sim_index(root_velocity=zeros, env_ids=ids)
        st = T._state(env)
        for i in range(6):
            pose = torch.zeros((m, 7), device=dev)
            for k, (_, _, L) in enumerate(lays):
                x, y, z = L.pose[i, :3]
                w, qx, qy, qz = L.pose[i, 3:]
                pose[k] = torch.tensor([x, y + self.DY, z + T.TABLE_TOP, qx, qy, qz, w])
            st["ref"][ids, i] = pose[:, :3]
            pose[:, :3] += origins
            env.scene[f"obj{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene[f"obj{i}"].write_root_velocity_to_sim_index(root_velocity=zeros, env_ids=ids)
        # basket footprint into the env state (the env's own progress terms read it; unused by V4's judge)
        for k, (_, _, L) in enumerate(lays):
            st["basket"][ids[k]] = torch.tensor([[bx, by + self.DY, byaw] for bx, by, byaw in L.baskets], device=dev)
        home_i = torch.tensor(HOME - DQ, device=dev, dtype=torch.float32).expand(m, -1)
        s0 = np.zeros((m, 2), np.float32)
        if SLIDE0 > 0:
            for k, (_, idx, _) in enumerate(lays):
                s0[k] = np.random.default_rng(int(self.seed) * 100003 + int(idx) + 7).uniform(-SLIDE0, SLIDE0, 2)
        if os.environ.get("V4_SLIDE0_FIX"):  # nvcomp-fixlay
            s0[:] = [float(v) for v in os.environ["V4_SLIDE0_FIX"].split(",")]
        if not hasattr(self, "slide0"):
            self.slide0 = np.zeros((self.n, 2), np.float32)
        for k, (r, _, _) in enumerate(lays):
            self.slide0[r] = s0[k]
        s0_t = torch.tensor(s0, device=dev)
        open_q = GRIP_OPEN
        self.grip_t[ids] = GRIP_OPEN
        for a, robot in enumerate(self.robots):
            jids = list(self.jid[a]) + [self.gid[a], self.sid[a]]
            pos = torch.cat((home_i, torch.full((m, 1), open_q, device=dev), s0_t[:, a:a + 1]), -1)
            if os.environ.get("V4_HOME_PAN"):  # nvcomp-fixlay
                pos[:, 0] = float(os.environ["V4_HOME_PAN"].split(",")[a])
            if os.environ.get("V4_HOME_Q"):  # nvcomp-homeq
                _q = [float(_v) for _v in os.environ["V4_HOME_Q"].split(",")[a].split("/")]
                pos[:, :len(_q)] = torch.tensor(_q, device=dev, dtype=pos.dtype)
            robot.write_joint_position_to_sim_index(position=pos, joint_ids=jids, env_ids=ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(pos), joint_ids=jids, env_ids=ids)
            robot.set_joint_position_target_index(target=pos, joint_ids=jids, env_ids=ids)
        st["slide_q"][ids] = s0_t
        st["slide_target"][ids] = s0_t
        self._clear_clutter(lays)
        if self.rec is not None:
            self.rec.new_episodes(lays)
        if self.pol is not None:
            self.pol.new_episodes(lays)
        for k, (r, idx, L) in enumerate(lays):
            self.eps[r] = Episode(self, r, idx, L)
            self.I[r] = 0.0
            if self.video and r < self.video["envs"]:
                self.video["frames"][r] = []

    def _clear_clutter(self, lays):
        """User 11/23: Isaac's random clutter (WX_CLUTTER, YCB props) must never stand in / near the vessels or in the
        arms' way (sim/bimanual/mj_replay._clear_clutter, which knows the whole replayed motion). V4 only knows the
        layout, so the keep-out = every vessel start, the basket footprints, the rack, the slide rails, and the lines
        pan axis -> commanded vessel -> its destination; clutter closer than V4_CLUTTER_CLR (0.12 m) is moved under the
        floor for this episode, clutter clear of it is put back where wx_env drew it."""
        try:
            from . import wx_env as W
        except Exception:  # noqa: BLE001
            return
        n_cl = int(getattr(W, "CLUTTER", 0) or 0)
        if not n_cl or not lays:
            return
        env, dev = self.env, self.dev
        clr = _f("V4_CLUTTER_CLR", 0.12)
        if not hasattr(self, "clutter0"):
            self.clutter0 = {}
        hide_z = W.ROOM_Z - 2.0
        n_hid, n_back = 0, 0
        for r, idx, L in lays:
            pts = [L.pose[i, :2] for i in range(6)]
            for bx, by, byaw in L.baskets:  # footprint (+ wall) sampled on a 3 cm grid
                c, s_ = math.cos(byaw), math.sin(byaw)
                for u in np.linspace(-S.IN_L / 2 - S.B_WALL, S.IN_L / 2 + S.B_WALL, 7):
                    for v in np.linspace(-S.IN_W / 2 - S.B_WALL, S.IN_W / 2 + S.B_WALL, 5):
                        pts.append(np.array([bx + c * u - s_ * v, by + s_ * u + c * v]))
            if L.rack:
                pts.append(np.array(S.RACK_XY))
            for k in range(2):  # slide rails (pan axis travel +-SLIDE_MAX)
                for y in np.linspace(-S.SLIDE_MAX, S.SLIDE_MAX, 5):
                    pts.append(np.array([L.pan[k][0], L.pan[k][1] + y]))
            mid = 0.5 * (L.pan[0][0] + L.pan[1][0])
            for i, j in L.pairs:
                a0 = L.pose[i, :2]
                k = 0 if a0[0] < mid else 1
                dst = np.array(S.RACK_XY) if (L.rack and S.OBJ_TYPE[i] == 0) else np.array(R.Episode.zone(L, j, S.OBJ_TYPE[i]))
                pan = np.array(L.pan[k])
                for a_, b_ in ((pan, a0), (a0, dst), (dst, pan)):
                    for f in np.linspace(0, 1, 12):
                        pts.append(a_ + (b_ - a_) * f)
            P_ = torch.tensor(np.array(pts) + np.array([0.0, self.DY]), dtype=torch.float32, device=dev)
            org = env.scene.env_origins[r]
            for ci in range(n_cl):
                obj = env.scene[f"clutter{ci}"]
                pose = obj.data.root_pose_w.torch[r:r + 1].clone()
                pl = pose[0, :3] - org
                if float(pl[2]) > W.ROOM_Z - 1.0:  # visible (on the table / floor): wx_env's current draw
                    self.clutter0[(r, ci)] = pose.clone()
                base_ = self.clutter0.get((r, ci))
                if base_ is None:
                    continue
                pb = base_[0, :3] - org
                if float(pb[2]) < W.ROOM_Z + 0.3:  # floor-standing furniture: not on the table
                    continue
                reach = W.PROP_DIMS.get(ci, (0.0, 0.0))[1] if hasattr(W, "PROP_DIMS") else 0.0
                near = float(torch.linalg.vector_norm(P_ - pb[:2], dim=-1).min()) < clr + reach
                new = base_.clone()
                if near:
                    new[0, 2] = hide_z + org[2]
                if abs(float(new[0, 2] - pose[0, 2])) > 1e-4:
                    obj.write_root_pose_to_sim_index(root_pose=new, env_ids=torch.tensor([r], device=dev))
                    n_hid += int(near)
                    n_back += int(not near)
        if n_hid or n_back:
            print(f"V4_CLUTTER hidden {n_hid}, restored {n_back} (keep-out {clr} m + prop reach) for envs {[r for r, _, _ in lays]}", flush=True)

    def _finish(self, r, why=None):
        ep = self.eps[r]
        res = ep.result(why)
        self.eps[r] = None
        if self.rec is not None:
            self.rec.finish(r, res)
        if self.wanted is None or ep.idx in self.wanted:
            if self.REC:
                res = {k: v for k, v in res.items() if k != "diag"}
            self.results[ep.idx] = res
            with open(os.path.join(self.out, "episodes.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(res, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
            arm_ok = {s: (int(sum(v["ok"])), len(v["ok"])) for s, v in res["arms"].items()}
            print(f"V4_EP {ep.idx:4d} env={r} ok={int(res['ok'])} t={res['t']:5.1f}s arms={arm_ok} "
                  f"fails={ {s: v['fail'] for s, v in res['arms'].items() if v['fail']} }", flush=True)
            if len(self.results) % 16 == 0 or len(self.results) >= self.target:
                self._summary()
        if self.pol is not None and self.pol.vid_n:
            self.pol.finish(r, ep.idx, res["ok"])
        if RL and self.pol is not None:
            self.pol.events.append((int(r), int(ep.idx), bool(res["ok"]), float(res["t"])))
        if self.video and r in self.video["frames"]:
            fr = self.video["frames"].pop(r)
            keep = (not res["ok"]) or self.video["ok_kept"] < self.video["ok_max"]
            if keep and fr and (self.wanted is None or ep.idx in self.wanted):
                if res["ok"]:
                    self.video["ok_kept"] += 1
                path = os.path.join(self.out, "clips", f"ep{ep.idx:03d}_{'ok' if res['ok'] else 'fail'}.mp4")
                try:
                    import imageio.v2 as iio  # noqa: PLC0415

                    iio.mimwrite(path, fr, fps=15, codec="libx264", quality=7)
                except Exception as e:  # noqa: BLE001
                    np.save(path[:-4] + ".npy", np.stack(fr))
                    print(f"V4_VIDEO mp4 failed ({e})", flush=True)
        if self.next_idx < self.target + (0 if self.video is None else 0):
            self.pending.append(r)
        if len(self.results) >= self.target:
            self._summary(final=True)
            os._exit(0)

    def _summary(self, final=False):
        rows = [self.results[k] for k in sorted(self.results)]
        n = len(rows)
        per = {s: sum(sum(r["arms"][s]["ok"]) for r in rows) for s in SIDES}
        tot = {s: sum(len(r["arms"][s]["ok"]) for r in rows) for s in SIDES}
        fails = {}
        for r in rows:
            for v in r["arms"].values():
                for f in v["fail"]:
                    k = f.split("(")[0]
                    fails[k] = fails.get(k, 0) + 1
        summ = {"episodes": n, "joint": sum(r["ok"] for r in rows) / max(n, 1),
                "per_arm_task": {s: (per[s] / tot[s] if tot[s] else None) for s in SIDES}, "n_tasks": tot,
                "fail_kinds": fails, "rack": self.rack, "seed": self.seed, "wall_s": round(time.time() - self.t_start, 1),
                "steps": self.steps, "scale": self.scale, "DY": self.DY}
        print(("V4_SUMMARY " if final else "V4_PROGRESS ") + json.dumps(summ), flush=True)
        if final:
            json.dump({"summary": summ, "episodes": rows}, open(os.path.join(self.out, "summary.json"), "w"), indent=1,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))

    def reset(self, ids):
        """Env terminations (only ``dropped``: a vessel fell off the table; time-out / success end are disabled)."""
        for r in ids.tolist():
            if self.eps[r] is not None:
                self._finish(r, why="env_reset(dropped_off_table)")
            if r not in self.pending:
                self.pending.append(r)

    # ------------------------------------------------------------ control
    def act(self) -> torch.Tensor:
        env = self.env
        if POLICY and self.pol is None:
            self.pol = PolicyDriver(self)
        if self.pending:
            rows, self.pending = [r for r in self.pending if self.next_idx < self.target or False], []
            rows = rows[: max(0, self.target - self.next_idx)]
            self._start(rows)
        self._snapshot()
        if (not self.fk_checked and self.steps >= 5) or self.steps in (150, 300, 450):
            self._fk_check()
            self.fk_checked = True
        n = self.n
        act = np.zeros((n, 12), dtype=np.float32)
        slide_t = np.zeros((n, 2), dtype=np.float32)
        grip_t = np.full((n, 2), GRIP_OPEN, dtype=np.float32)
        hold = np.zeros(n, dtype=bool)
        if self.pol is not None:
            self.pol.update([r for r in range(n) if self.eps[r] is not None and not self.eps[r].tk])
        for r in range(n):
            ep = self.eps[r]
            if ep is None:
                hold[r] = True
                continue
            ep.step()
            for a, s in enumerate(SIDES):
                arm = ep.arms[s]
                x_cmd = np.r_[arm.q_cmd, arm.slide_cmd]
                q_t = arm.q_cmd - DQ  # Isaac joints
                if DART_S > 0 and arm.plan is not None and getattr(ep, "_dart_on", None) is not False:
                    if getattr(ep, "_dart_on", None) is None:
                        ep._dart_on = bool(np.random.random() < DART_P)
                    if ep._dart_on:
                        nz = getattr(ep, "_dart_n", None)
                        if nz is None:
                            nz = ep._dart_n = np.zeros((2, 5))
                        k_ = math.exp(-CTRL_DT / DART_TAU)
                        nz[a] = k_ * nz[a] + math.sqrt(1 - k_ * k_) * np.random.normal(0.0, DART_S, 5)
                        q_t = q_t + nz[a]
                ff = (self.km[a].gravity(x_cmd) / np.maximum(self.kp[a][r], 1e-3)) * self.FF if self.FF else 0.0
                qm = self.snap["q_isaac"][s][r]
                self.I[r, a] = np.clip(self.I[r, a] + self.KI * (q_t - qm), -self.I_MAX, self.I_MAX)
                vff = 0.0
                if self.VFF and arm.plan is not None:  # velocity feed-forward: the PD's damping term (kd / kp) x qdot*
                    # ep.step() already advanced ep.t: q_cmd = plan(ep.t - dt); central difference around it (11/23 audit:
                    # reading plan(ep.t + dt) doubled the feed-forward and the arm ran ahead of the plan)
                    tau = ep.t - arm.t0 - CTRL_DT
                    _, xa_ = arm.plan.at(tau + CTRL_DT)
                    _, xb_ = arm.plan.at(max(tau - CTRL_DT, 0.0))
                    vff = self.VFF * (xa_[:5] - xb_[:5]) / (2 * CTRL_DT) * self.kd[a][r] / np.maximum(self.kp[a][r], 1e-3)
                goal = q_t + ff + vff + self.I[r, a]
                act[r, 6 * a: 6 * a + 5] = np.clip((goal - qm) / self.scale, -1.0, 1.0)
                act[r, 6 * a + 5] = 1.0 if arm.grip_cmd > 0.5 * (GRIP_OPEN + P.GRIP_CLOSED) else -1.0
                grip_t[r, a] = arm.grip_cmd
                slide_t[r, a] = arm.slide_cmd
        if CLR_EVERY > 0 and self.steps % CLR_EVERY == 0:  # nvcomp 11/26: arm-arm capsule clearance (policy + oracle)
            from sim.mj import coord as _C  # noqa: PLC0415
            for r in range(n):
                ep = self.eps[r]
                if ep is None:
                    continue
                try:
                    c_ = _C.live_clear_any(ep.arms)
                except Exception:  # noqa: BLE001
                    continue
                ep._minclr = min(getattr(ep, "_minclr", 9.0), c_)
                ep._n_clr = getattr(ep, "_n_clr", 0) + 1
                ep._n_contact = getattr(ep, "_n_contact", 0) + int(c_ < 0.0)
                ep._n_near = getattr(ep, "_n_near", 0) + int(c_ < 0.02)
                try:
                    nc_, pen_ = mesh_contact(ep)
                except Exception as e_:  # noqa: BLE001
                    if not getattr(self, "_mc_warned", False):
                        print(f"V4_MESH_CONTACT failed: {e_!r}", flush=True)
                        self._mc_warned = True
                    nc_, pen_ = 0, 0.0
                ep._mc_n = getattr(ep, "_mc_n", 0) + int(nc_ > 0)
                ep._mc_pen = max(getattr(ep, "_mc_pen", 0.0), pen_)
        if CLR_EVERY > 0 and self.steps % CLR_EVERY == 0:  # nvcomp 11/28: vessel speed spikes = sim ejection detector
            for r in range(n):
                ep = self.eps[r]
                if ep is None:
                    continue
                try:
                    P_ = np.array([np.asarray(ep.vessel(i)[0], dtype=float)[:3] for i in range(ep.script.snap["obj_p"].shape[1])])
                except Exception:  # noqa: BLE001
                    continue
                prev = getattr(ep, "_vprev", None)
                ep._vprev = P_
                if prev is None:
                    continue
                sp = np.linalg.norm(P_ - prev, axis=1) / (CLR_EVERY * CTRL_DT)
                k = int(sp.argmax())
                ep._vmax = max(getattr(ep, "_vmax", 0.0), float(sp[k]))
                if sp[k] > EJ_V:
                    ep._ej = getattr(ep, "_ej", 0) + 1
                    if not hasattr(ep, "_ej_first"):
                        ep._ej_first = [k, round(float(ep.t), 2), round(float(sp[k]), 2), [round(float(x), 3) for x in prev[k]], [round(float(x), 3) for x in P_[k]]]
        if PLAYBACK is not None:  # nvcomp-playback: joints of every running env follow the recorded real episode
            rows_pb = [r for r in range(n) if self.eps[r] is not None]
            if rows_pb:
                Q = np.zeros((len(rows_pb), 14), np.float32)
                for k_, r in enumerate(rows_pb):
                    ep = self.eps[r]
                    kk = getattr(ep, "_pb_k", 0)
                    ep._pb_k = kk + 1
                    Q[k_] = PLAYBACK[min(kk, len(PLAYBACK) - 1)]
                    act[r, :] = 0.0
                    slide_t[r] = Q[k_, 12:14]
                    grip_t[r] = (Q[k_, 5], Q[k_, 11])
                ids_pb = torch.tensor(rows_pb, device=self.dev)
                for a, robot in enumerate(self.robots):
                    jids = list(self.jid[a]) + [self.gid[a], self.sid[a]]
                    pos = torch.tensor(np.concatenate([Q[:, 6 * a:6 * a + 6], Q[:, 12 + a:13 + a]], 1), device=self.dev)
                    robot.write_joint_position_to_sim_index(position=pos, joint_ids=jids, env_ids=ids_pb)
                    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(pos), joint_ids=jids, env_ids=ids_pb)
                    robot.set_joint_position_target_index(target=pos, joint_ids=jids, env_ids=ids_pb)
        # finished episodes are judged on THIS step's state (before the new action)
        for r in range(n):
            ep = self.eps[r]
            if ep is not None and ep.done:
                self._finish(r)
        # idle envs (no episode): hold still
        for r in np.nonzero(hold)[0]:
            for a, s in enumerate(SIDES):
                act[r, 6 * a: 6 * a + 5] = 0.0
                act[r, 6 * a + 5] = 1.0
                slide_t[r, a] = self.snap["x"][s][r, 5]
        self.grip_t[:] = torch.tensor(grip_t, device=self.dev)
        st = T._state(env)
        tgt = torch.tensor(slide_t, device=self.dev)
        for a, robot in enumerate(self.robots):
            robot.set_joint_position_target_index(target=tgt[:, a:a + 1].contiguous(), joint_ids=[self.sid[a]])
        st["slide_target"][:] = tgt
        st["slide_q"][:] = torch.tensor(np.stack([self.snap["x"][s][:, 5] for s in SIDES], -1), device=self.dev,
                                        dtype=torch.float32)
        if self.video:
            self._frame()
        if self.REC:
            if self.rec is None:
                self.rec = VlaRec(self)
                self.rec.new_episodes([(r, self.eps[r].idx, self.eps[r].lay) for r in range(n) if self.eps[r] is not None])
            self.rec.record([r for r in range(n) if self.eps[r] is not None], act)
        self.steps += 1
        if self.debug and self.steps % 10 == 0:
            for r in range(min(self.n, 2)):
                ep = self.eps[r]
                if ep is None:
                    continue
                for a_, s in enumerate(SIDES):
                    arm = ep.arms[s]
                    if arm.stage in ("idle", "parked") and arm.phase in ("hold", "idle", "park"):
                        continue
                    x = self.snap["x"][s][r]
                    tip, _ = self.kin[s].fk(x)
                    tipc, _ = self.kin[s].fk(np.r_[arm.q_cmd, arm.slide_cmd])
                    print(f"V4_DBG env={r} t={ep.t:5.2f} {s}:{arm.stage}/{arm.phase} q={np.round(x[:5], 3).tolist()} "
                          f"cmd={np.round(arm.q_cmd, 3).tolist()} sl={x[5]:+.3f}->{arm.slide_cmd:+.3f} "
                          f"grip={arm.grip_cmd:+.2f} tip={np.round(tip, 3).tolist()} tip_cmd={np.round(tipc, 3).tolist()} "
                          f"a={np.round(act[r, 6 * a_: 6 * a_ + 6], 2).tolist()}", flush=True)
        return torch.tensor(act, device=self.dev)

    def _frame(self):
        env = self.env
        if not self.video.get("posed") and "top_cam" in env.scene.sensors:
            self.video["posed"] = True  # the collection's D435 top camera: keep its pose
        cam = env.scene["view_cam"] if "view_cam" in env.scene.keys() else None
        if not self.video.get("posed"):
            eye = np.array([float(v) for v in os.environ.get("V4_EYE", "0.17,-0.78,0.62").split(",")])
            look = np.array([float(v) for v in os.environ.get("V4_LOOK", "0.17,0.03,0.04").split(",")])
            o = env.scene.env_origins
            cam.set_world_poses_from_view(o + o.new_tensor(eye), o + o.new_tensor(look))
            self.video["posed"] = True
            return
        if not self.video["frames"] or self.steps % 2:
            return
        def grab(name):
            x = env.scene.sensors[name].data.output["rgb"] if name in env.scene.sensors else None
            if x is None:
                return None
            x = (x.torch if hasattr(x, "torch") else x)[..., :3]
            if x.is_floating_point():
                x = (x.clamp(0, 1) * 255) if float(x.max()) <= 1.0 else x.clamp(0, 255)
            return x.to(torch.uint8)

        view = grab("top_cam") if "top_cam" in env.scene.sensors else grab("view_cam")
        wl, wr = grab("wrist_left"), grab("wrist_right")
        for r, fr in self.video["frames"].items():
            if self.eps[r] is not None and self.eps[r].t < 0.15:  # reset poses show one step later: skip the old scene
                continue
            img = view[r]
            if wl is not None and wr is not None:  # view | (wrist left over wrist right), each wrist half the height
                h = img.shape[0] // 2
                ws = [torch.nn.functional.interpolate(w[r].permute(2, 0, 1)[None].float(), size=(h, h), mode="bilinear",
                                                      align_corners=False)[0].permute(1, 2, 0).round().clamp(0, 255)
                      .to(torch.uint8) for w in (wl, wr)]
                img = torch.cat((img[: 2 * h], torch.cat(ws, 0)), 1)
            fr.append(img.cpu().numpy())


def install_v4() -> list[str]:
    """Callback: the oracle replaces the policy's actions; episodes are run and judged by the oracle itself."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from .scripted import _script_class

    from . import wx_student

    wx_student.register()  # BiTidy-CupBasket-Wrist-SO101(-Render): wrist cameras for the clips
    try:  # a YCB clutter texture (4096^2 RGBA) failed to load under memory pressure and the renderer init raised
        # (prb_b81, 11/23): retry, then fall back to a flat grey texture instead of crashing the run
        import gc

        from newton._src.sensors.warp_raytrace import render_context as _rc

        _orig_lt = _rc.load_texture

        def _safe_load_texture(tex):
            for k in range(3):
                px = _orig_lt(tex)
                if px is not None:
                    return px
                gc.collect()
                time.sleep(0.5 * (k + 1))
            print(f"V4_TEXTURE failed to load {tex}: flat grey instead", flush=True)
            return np.full((4, 4, 4), 128, dtype=np.uint8)

        _rc.load_texture = _safe_load_texture
    except Exception as e:  # noqa: BLE001
        print(f"V4_TEXTURE guard not installed ({e})", flush=True)
    inner_step = RslRlVecEnvWrapper.step
    st: dict = {}

    def step(self, actions):
        env = self.unwrapped
        if "script" not in st:
            st["script"] = _script_class(os.environ.get("BITIDY_SCRIPT", "oracle_cup_basket_v4:CupBasketScriptV4"))(env)
        script = st["script"]
        a = script.act()
        result = inner_step(self, a)
        dones = result[2].bool()
        ids = dones.nonzero().squeeze(-1)
        if len(ids):
            script.reset(ids)
        return result

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]


# --- nvcomp policy tracer (12/1): V4_POLTRACE=<dir> logs every control step of V4_POLICY episodes: per arm the measured
# tip, the commanded tip (FK of the policy's joint command), jaw command / measured jaw; every commanded vessel's pose.
# No behaviour change.
_PT_DIR = os.environ.get("V4_POLTRACE", "")
if _PT_DIR:
    import json as _ptj

    os.makedirs(_PT_DIR, exist_ok=True)
    _PT_F = open(os.path.join(_PT_DIR, f"pt_{os.getpid()}.jsonl"), "a", buffering=1)
    _pt_upd0 = PolicyDriver.update

    def _pt_update(self, rows):
        _pt_upd0(self, rows)
        try:
            Sn = self.sc.snap
            for r in rows:
                ep = self.sc.eps[r]
                row = {"ep": int(ep.idx), "t": round(float(ep.t), 3), "k": int(self.k[r])}
                for s_ in ("L", "R"):
                    a = ep.arms[s_]
                    tip, _ = ep.kin[s_].fk(ep.arm_x(s_))
                    tc, _ = ep.kin[s_].fk(np.r_[np.asarray(a.q_cmd, float), float(a.slide_cmd)])
                    row[s_] = {"tip": [round(float(v), 4) for v in tip], "tc": [round(float(v), 4) for v in tc],
                               "gc": round(float(a.grip_cmd), 3), "g": round(float(Sn["grip"][s_][r]), 3)}
                o = []
                for i, j in ep.pairs:
                    c, q = ep.vessel(i)
                    o.append([int(i), int(j)] + [round(float(v), 4) for v in c] + [round(float(tilt_of(q)), 3)])
                row["o"] = o
                _PT_F.write(_ptj.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _PT_F.write(_ptj.dumps({"err": repr(e_)}) + "\n")

    PolicyDriver.update = _pt_update
