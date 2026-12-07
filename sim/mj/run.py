r"""Fast MuJoCo episodes for the exact-state planner (11/22).

    D:\work\so101-carry-rl\.venv\Scripts\python.exe -m sim.mj.run --episodes 20 [--rack] [--video 3] [--seed 1]

Per episode: basket row (jitter), 6 vessels on the desk (never on a slide stage / basket / rack / each other), an
instruction of 1-2 (vessel -> basket) pairs (cups -> rack with --rack), arms assigned by side (vessel x vs the midpoint of
the pan axes). Both arms run their plans at the same time; the basket row is a mutex. Reports per-episode / per-arm
success, failure reasons, timings; writes runs/mj/<tag>/summary.json and optional mp4s (top camera).
"""

import argparse
import json
import math
import os
import time

import mujoco
import numpy as np

from . import planner as P
from . import scene as S

CTRL_DT = 1.0 / 30.0
RACK_TILT = float(os.environ.get("MJ_RACK_TILT", 0.3))  # rad the cup is tilted when it is let go into the rack funnel
RACK_OFF = float(os.environ.get("MJ_RACK_OFF", 0.0))  # m its bottom is off the bore axis, toward the arm
RACK_REL_Z = float(os.environ.get("MJ_RACK_REL_Z", 0.125))  # cup bottom at release: already inside the funnel (top 0.144), tilted
RETRACT = float(os.environ.get("MJ_RETRACT", 0.06))  # m pulled back toward the arm after the grasp (curved carry)
CURVE_BULGE = float(os.environ.get("MJ_CURVE_BULGE", 0.04))  # m the carry curve bows back toward the arm
RETRACT_UP = float(os.environ.get("MJ_RETRACT_UP", 0.02))
RACK_KEEP = float(os.environ.get("MJ_RACK_KEEP", 0.06))  # was 0.015: the gripper and blades hit the funnel
PREP = os.environ.get("MJ_PREP", "1") == "1"  # waiting arm pre-positions (slide + ready pose) during the other's task
PREP_LIFT = float(os.environ.get("MJ_PREP_LIFT", 0.2))  # shoulder lift eased forward (rad): ready pose ~25 cm up, facing the vessel
PLACE_W = float(os.environ.get("MJ_PLACE_W", 0.5))  # pick cost per deg the place pose would miss
PLACE_DYAW = tuple(math.radians(a) for a in (0, 40, -40, 80, -80, 120, -120, 180))
REACH_PREF = float(os.environ.get("MJ_REACH_PREF", 0.21))  # m from the pan axis: comfortable SO-101 reach
RACK_AVOID_R = float(os.environ.get("MJ_RACK_AVOID_R", 0.11))
RACK_CLEAR_Z = float(os.environ.get("MJ_RACK_CLEAR_Z", 0.165))  # vessel bottom height when passing over the rack
LOWER_T_RACK = float(os.environ.get("MJ_LOWER_T_RACK", 0.0))  # s, minimum rack lowering time (0 = speed-limited only)
ALIGN_T_RACK = float(os.environ.get("MJ_ALIGN_T_RACK", 1.5))
TOKEN_MARGIN = float(os.environ.get("MJ_TOKEN_MARGIN", 0.10))
TOKEN_ON = os.environ.get("MJ_TOKEN", "1") == "1"  # nvcomp: 0 = no token (both arms work at once), headroom test  # m the leaving tip must be past the middle
ROW_MUTEX = os.environ.get("MJ_ROW_MUTEX", "1") == "1"  # nvcomp: 0 = no basket-row mutex (the learned policy yields instead)
# User 11/23 (VLA generalisation, collection batch 3 "failure recovery"): with probability MJ_PERTURB the FIRST grasp
# attempt of a task aims MJ_PERTURB_D m (random range, random direction) off the vessel, so it closes on air / the rim
# and misses; the normal miss -> open-up -> regrasp path then demonstrates the recovery. ArmRunner.pert_id is the
# running attempt's id (0 = normal) and pert_ok the ids that held anyway; recorders mark those frames (bad labels).
PERTURB = float(os.environ.get("MJ_PERTURB", 0.0))
PERTURB_D = tuple(float(v) for v in os.environ.get("MJ_PERTURB_D", "0.035,0.055").split(","))
_PRNG = np.random.default_rng(int(os.environ.get("SEED", "0") or 0) * 7919 + 13)
REL_OPEN = float(os.environ.get("MJ_REL_OPEN", 0.0 if S.PRB else 0.40))
# User 11/23 20:30: a rack cup that stays wedged tilted in the funnel mouth after the release gets HOOKED in - the closed
# gripper goes into its opening, lifts it a little while dragging it over the bore, pulls out; the cup slides down. At most MJ_NUDGE_MAX nudges per cup; MJ_NUDGE=0 turns it off.
NUDGE = os.environ.get("MJ_NUDGE", "1") == "1"
NUDGE_MAX = int(os.environ.get("MJ_NUDGE_MAX", 2))
HOOK_DEPTH = float(os.environ.get("MJ_HOOK_DEPTH", 0.025))  # m the closed gripper goes into the cup opening
HOOK_LIFT = float(os.environ.get("MJ_HOOK_LIFT", 0.012))  # m it lifts while dragging the opening over the bore  # gripper angle at the release (rad)
OPEN_T = float(os.environ.get("MJ_OPEN_T", 1.2 if S.PRB else 0.4))  # slow open: the fully closed soft blades spring
# back and kick the vessel (bowls spun 2-5 rad/s) and a fast open left cups hanging on the fixed blade
STACK_UP = float(os.environ.get("MJ_STACK_UP", 0.022 if S.PRB else 0.0))
# nvcomp 11/30: a cup only drops into the cup below when its bottom is within 4.5 mm of that cup axis (mouth inner
# radius 22.5 mm - bottom radius 18 mm). Isaac traces (93 nest scenes): <= 4.5 mm always nested, > 4.5 mm 38 %; the
# open-loop aim was off by 6.7 mm (median) and the sticky Isaac drives creep / jump by mm while the vessel is lowered.
# MJ_TRIM_TOL > 0: closed-loop stack release (ArmRunner._stack_tail / _trim_back / _apply).
TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))  # m: bottom-to-axis error that triggers the plunge (0 = off)
TRIM_RETRY = int(os.environ.get("MJ_TRIM_RETRY", 3))  # back-ups when the bottom did not go into the mouth
TRIM_HOVER = float(os.environ.get("MJ_TRIM_HOVER", 0.008))  # m: hover with the bottom this far above the lower rim
TRIM_HOLD = float(os.environ.get("MJ_TRIM_HOLD", 0.07))  # s between the trigger and the plunge
TRIM_TMAX = float(os.environ.get("MJ_TRIM_TMAX", 3.0))  # s: longest hover
TRIM_K = float(os.environ.get("MJ_TRIM_K", 1.0))  # 1/s integral gain of the tip correction
TRIM_V = float(os.environ.get("MJ_TRIM_V", 0.008))  # m/s: fastest correction
TRIM_V_GO = float(os.environ.get("MJ_TRIM_V_GO", 0.012))  # m/s: the held vessel may still move this fast at the trigger
TRIM_LOWER_T = float(os.environ.get("MJ_TRIM_LOWER_T", 0.3))  # s: the plunge
TRIM_CARRY_UP = float(os.environ.get("MJ_TRIM_CARRY_UP", 0.015))  # m: a stack placement arrives this much higher (the
# sagging Isaac arm brought the held bottom in < 3 mm over the lower rim in 20 % of the approaches and knocked the vessel)
TRIM_TG_MAX = float(os.environ.get("MJ_TRIM_TG_MAX", 0.008))  # m: closed loop only where the mouth tolerance is tighter than
# this (cups 4.5 mm). Bowls (14.7 mm) keep the open-loop release: 7/7 with it, 4/7 with the closed loop (released tilted).
TRIM_T_IN = float(os.environ.get("MJ_TRIM_T_IN", 0.8))  # s: longest wait at the release pose for the bottom to be in the mouth
# nvcomp-stackkick (12/3): MJ_STACK_KICK=radial,tangential (m) - an open-loop stack release (bowl onto bowl) is aimed
# this far beyond the lower vessel's axis, because the vessel swings back toward the tip while the jaws open (kick_patch.py)
STACK_KICK = tuple(float(v) for v in os.environ["MJ_STACK_KICK"].split(",")) if os.environ.get("MJ_STACK_KICK") else None
# MJ_REL_COMP="cf:r,t/bf:r,t/bs:r,t" (m): the same compensation per release kind - c/b = cup/bowl, f/s = onto the basket
# floor / onto a vessel (open-loop releases only; the closed-loop cup stack is not touched). bs defaults to MJ_STACK_KICK.
REL_COMP = {kv.split(":")[0]: tuple(float(v) for v in kv.split(":")[1].split(",")) for kv in os.environ.get("MJ_REL_COMP", "").replace(";", "/").split("/") if ":" in kv}
if STACK_KICK is not None:
    REL_COMP.setdefault("bs", STACK_KICK)
# MJ_STACK_UP_BOWL (m): release height of a bowl over its nested position, on top of PLACE_UP (default = MJ_STACK_UP). The
# swing grows with the drop (floor release: 5 mm drop -> 4 mm swing; stack: 15 mm -> 10 mm), so a lower release lands truer.
STACK_UP_BOWL = float(os.environ.get("MJ_STACK_UP_BOWL", os.environ.get("MJ_STACK_UP", 0.022 if S.PRB else 0.0)))
# Closed-loop bowl stack (MJ_TRIM_TG_MAX >= 0.015 lets bowls use the hover servo of the cups): the servo target is the
# live lower-bowl axis + the bs compensation; trigger / open-check tolerances for a compensated vessel:
TRIM_TOL_KC = float(os.environ.get("MJ_TRIM_TOL_KC", 0.003))
TRIM_TIN_KC = float(os.environ.get("MJ_TRIM_TIN_KC", 0.005))
PLACE_UP = float(os.environ.get("MJ_PLACE_UP", 0.008 if S.PRB else 0.003))  # let go this far above the support (PRB: the
# soft blades let the vessel hang a few mm lower than planned; pushing it into the basket floor blows the contacts up)
# nvcomp-replace (12/3): MJ_REPLACE=<n> extra pick+place attempts when the released vessel is not placed (replace_patch.py)
REPLACE = int(os.environ.get("MJ_REPLACE", 0))
REPLACE_TILT = float(os.environ.get("MJ_REPLACE_TILT", 1.2))
# nvcomp-beside (12/3): MJ_CUP_BESIDE=1 -> a cup whose zone already holds a cup goes to the free bowl zone of the basket
# instead of into that cup (beside_patch.py). Off by default: nesting is the agreed behaviour.
CUP_BESIDE = os.environ.get("MJ_CUP_BESIDE", "0") == "1"
# nvcomp-carryclear (12/3): MJ_CARRY_CLEAR=<m> -> the carried bottom stays this far above the top of every vessel that
# rests in the destination basket (carry_patch.py); 0 = off
CARRY_CLEAR = float(os.environ.get("MJ_CARRY_CLEAR", 0.0))
EP_T = 60.0
# nvcomp 11/25 smoothness knobs (defaults = the colleague's values)
CLOSE_T = float(os.environ.get("MJ_CLOSE_T", 0.6))  # s the jaws close at the grasp pose
SETTLE_T = float(os.environ.get("MJ_SETTLE_T", 0.25))  # s held still after closing
CLOSE_EARLY = float(os.environ.get("MJ_CLOSE_EARLY", 0.0))  # fraction of the descent during which closing starts
CLOSE_PART = float(os.environ.get("MJ_CLOSE_PART", 0.35))  # share of the jaw travel done during the descent
ZONE_MARGIN = 0.008
X_MID = 0.5 * (S.PAN_X[0] + S.PAN_X[1])
HOME = np.array([-0.122, -0.907, 0.191, 1.477, -0.775])  # the real robot's rest (Isaac WORKSHOP_INITIAL_JOINT_POSITION, MuJoCo convention)
RAND = os.environ.get("MJ_RAND", "1") == "1"  # collection-4 randomization (user 11/22: as the earlier data / deployment)
RAND_BASE = RAND and os.environ.get("MJ_RAND_BASE", "1") == "1"
RAND_ROW = RAND and os.environ.get("MJ_RAND_ROW", "1") == "1"
RAND_PHYS = RAND and os.environ.get("MJ_RAND_PHYS", "1") == "1"
BASE_BACK, BASE_SIDE, BASE_JIT, BASE_YAW = 0.05, 0.05, 0.015, 0.05  # back 0.15 (collection 4) put the far basket zone out of reach (the arms are on a 104 mm stage): 0.05
ROW_JIT, ROW_YAW_J = 0.045, 0.25  # BITIDY_CB_ROW_JITTER / ROW_YAW
ROW_X, ROW_PITCH = 0.17, S.IN_W + 2 * S.B_WALL + 0.004  # cb3_geo.env ROW_X / ROW_GAP
STAGE_X = (S.PAN_X[0] + 0.105, S.PAN_X[1] - 0.105)  # vessels between the two stages' front edges (legs, end blocks)
OBJ_Y = (0.0, 0.42)
# commanded vessels stay where the slide (+-0.112) brings them in front of the arm: beyond ~0.26 m sideways the
# 5-joint arm can only twist sideways, and with the camera kept on top it cannot reach an exact rim pose
CMD_Y_MAX = float(os.environ.get("MJ_CMD_Y_MAX", 0.42))
# nvcomp-reallay (12/6): the real cell's layout by env (unset = unchanged, same RNG stream)
ROW_Y0 = float(os.environ.get("MJ_ROW_Y", "0.0").split(",")[0])
ROW_YR = [float(_v) for _v in os.environ.get("MJ_ROW_Y", "").split(",")] if "," in os.environ.get("MJ_ROW_Y", "") else None  # nvcomp-randlay
ROW_PERM = os.environ.get("MJ_ROW_PERM", "0") == "1"
SCATTER = os.environ.get("MJ_SCATTER", "0") == "1"  # nvcomp-scatter
_sp = lambda n_, d_: [float(_v) for _v in os.environ.get(n_, d_).split(",")]
SC_X, SC_Y, SC_YAW, SC_GAP = _sp("MJ_SCATTER_X", "0.11,0.23"), _sp("MJ_SCATTER_Y", "-0.22,0.36"), _sp("MJ_SCATTER_YAW", "0.6")[0], _sp("MJ_SCATTER_GAP", "0.02")[0]
OBJ_NEAR = os.environ.get("MJ_OBJ_NEAR", "0") == "1"
if os.environ.get("MJ_OBJ_Y"):
    OBJ_Y = tuple(float(_v) for _v in os.environ["MJ_OBJ_Y"].split(","))
SIDE_NAME = {"L": 0, "R": 1}


def yaw_quat(a):
    return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


def tilt_of(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return math.acos(np.clip(R[8], -1, 1))


_NOMINAL = {}


def _basket_gap(a, b):
    """Separating-axis gap (m) between two basket footprints (x, y, yaw); negative = overlap."""
    hx, hy = S.IN_L / 2 + S.B_WALL, S.IN_W / 2 + S.B_WALL

    def corners(bk):
        c, s_ = math.cos(bk[2]), math.sin(bk[2])
        return np.array([[bk[0] + c * u - s_ * v, bk[1] + s_ * u + c * v] for u in (-hx, hx) for v in (-hy, hy)])

    ca, cb = corners(a), corners(b)
    gap = -1e9
    for bk in (a, b):
        for ang in (bk[2], bk[2] + math.pi / 2):
            ax = np.array([math.cos(ang), math.sin(ang)])
            pa, pb = ca @ ax, cb @ ax
            gap = max(gap, max(pb.min() - pa.max(), pa.min() - pb.max()))
    return gap


class Episode:
    def __init__(self, m, ids, rng, rack=False, video_all=True):
        self.m, self.ids, self.rng, self.rack, self.video_all = m, ids, rng, rack, video_all
        self.d = mujoco.MjData(m)
        self.kin = {s: P.Kin(m, ids, s) for s in S.SIDES}
        self.layout()

    # ------------------------------------------------------------------ layout
    def layout(self):
        m, ids, rng, d = self.m, self.ids, self.rng, self.d
        row_y = -0.07 if self.rack else (float(rng.uniform(ROW_YR[0], ROW_YR[1])) if ROW_YR else ROW_Y0)
        slot_ = [int(v) for v in rng.permutation(3)] if ROW_PERM else [0, 1, 2]  # nvcomp-randlay
        self._place_stages()
        self._physics()
        rj = (ROW_JIT, ROW_JIT, ROW_YAW_J) if RAND_ROW else (0.03, 0.012, 0.12)
        for _ in range(500):  # basket row: jittered (collection-4 ranges), but never touching (>= 5 mm between the walls)
            dx, dy, dyaw = rng.uniform(-rj[0], rj[0]), rng.uniform(-rj[1], rj[1]), rng.uniform(-rj[2], rj[2])
            cx, cy = 0.5 * (self.pan[0][0] + self.pan[1][0]), row_y + dy
            self.baskets = []
            for j in range(3):
                o = (slot_[j] - 1) * (ROW_PITCH + 0.02)
                self.baskets.append((cx + dx - math.sin(dyaw) * o + rng.uniform(-0.005, 0.005),
                                     cy + math.cos(dyaw) * o + rng.uniform(-0.005, 0.005), dyaw + rng.uniform(-0.03, 0.03)))
            if all(_basket_gap(self.baskets[a], self.baskets[b]) >= 0.005 for a in range(3) for b in range(a + 1, 3)):
                break
        if SCATTER and not self.rack:  # nvcomp-scatter: every basket at its own random pose
            for _ in range(2000):
                bs_ = [(float(rng.uniform(SC_X[0], SC_X[1])), float(rng.uniform(SC_Y[0], SC_Y[1])), float(rng.uniform(-SC_YAW, SC_YAW))) for _k in range(3)]
                if all(_basket_gap(bs_[a], bs_[b]) >= SC_GAP for a in range(3) for b in range(a + 1, 3)):
                    self.baskets = bs_
                    break
        for j, (x, y, yaw) in enumerate(self.baskets):
            m.body_pos[ids.basket[j]] = [x, y, 0]
            m.body_quat[ids.basket[j]] = yaw_quat(yaw)
        # instruction first: 1-2 vessels, each to a basket (cups -> rack in rack mode); arm = side of the vessel
        k = rng.choice(6, size=1 if rng.random() < 0.4 else 2, replace=False)
        self.pairs = [(int(o), int(rng.integers(3))) for o in k]
        cmd = [o for o, _ in self.pairs]
        order = cmd + [o for o in rng.permutation(6) if o not in cmd]
        pts, self.start, self.presorted = [], np.zeros((6, 2)), []
        cmd_xy = []  # (start, destination) of each commanded vessel, filled as they are placed
        for i in order:
            g = S.GEO[S.OBJ_TYPE[i]]
            ok = False
            for _ in range(3000):
                x = rng.uniform(self.pan[0][0] + 0.105 + g["r_top"], self.pan[1][0] - 0.105 - g["r_top"])
                y = (-1 if OBJ_NEAR else rng.choice((-1, 1))) * rng.uniform(OBJ_Y[0], min(OBJ_Y[1], CMD_Y_MAX) if i in cmd else OBJ_Y[1])
                if self._clear(x, y, g["r_top"], pts) and (i in cmd or self._off_paths(x, y, g["r_top"], cmd_xy)):
                    ok = True
                    break
            a = ids.obj_q[i]
            if ok:
                pts.append((x, y, g["r_top"]))
                if i in cmd:
                    j = dict(self.pairs)[i]
                    dst = np.array(S.RACK_XY) if (self.rack and S.OBJ_TYPE[i] == 0) else self.zone(j, S.OBJ_TYPE[i])
                    cmd_xy.append((np.array([x, y]), dst))
                d.qpos[a:a + 3] = [x, y, 0.0005]
            else:  # no room on the desk: already sorted into a basket zone (stacked), like Isaac's pre-sorted vessels
                if i in cmd:
                    raise RuntimeError("no start for a commanded vessel")
                jb = int(rng.integers(3))
                xy = self.zone(jb, S.OBJ_TYPE[i])
                lv = sum(1 for o in self.presorted if o[1] == jb and S.OBJ_TYPE[o[0]] == S.OBJ_TYPE[i])
                self.presorted.append((i, jb))
                d.qpos[a:a + 3] = [xy[0], xy[1], 0.001 + S.B_FLOOR + lv * g["pitch"] + 0.0005]
                x, y = xy
            self.start[i] = (x, y)
            d.qpos[a + 3:a + 7] = yaw_quat(rng.uniform(-math.pi, math.pi))
        for s in S.SIDES:
            d.qpos[ids.qadr[s]] = HOME
            d.qpos[ids.slide_q[s]] = 0.0
            d.qpos[ids.grip_q[s]] = P.GRIP_OPEN
        if os.environ.get("MJ_LAYOUT_JSON"):  # nvcomp-fixlay: a given scene instead of the sampled one
            L_ = json.load(open(os.environ["MJ_LAYOUT_JSON"]))
            self.baskets = [tuple(float(v) for v in b) for b in L_["baskets"]]
            for j, (x, y, yaw) in enumerate(self.baskets):
                m.body_pos[ids.basket[j]] = [x, y, 0]
                m.body_quat[ids.basket[j]] = yaw_quat(yaw)
            self.pairs = [(int(o), int(b)) for o, b in L_["pairs"]]
            self.presorted = [(int(o), int(b)) for o, b in L_.get("presorted", [])]
            for i_, p_ in L_["objects"].items():
                a = ids.obj_q[int(i_)]
                d.qpos[a:a + 3] = [float(v) for v in p_[:3]]
                d.qpos[a + 3:a + 7] = yaw_quat(0.0)
                self.start[int(i_)] = (float(p_[0]), float(p_[1]))
        mujoco.mj_forward(m, d)

    @staticmethod
    def _off_paths(x, y, r, cmd_xy):
        """User 11/22: a vessel that is not commanded must not stand where the jaws reach for a commanded one
        (6 cm + its radius around it) nor on the carry path start -> destination (5 cm + its radius either side)."""
        p = np.array([x, y])
        for a, b in cmd_xy:
            if np.linalg.norm(p - a) < r + 0.025 + 0.06:
                return False
            ab = b - a
            t = np.clip((p - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0)
            if np.linalg.norm(p - (a + t * ab)) < r + 0.05:
                return False
        return True

    def _place_stages(self):
        """Each arm's whole slide stage (with the arm on it) is placed per episode like the earlier collection:
        back along its facing axis U(0, BASE_BACK), sideways +-BASE_SIDE, +-BASE_JIT xy jitter, +-BASE_YAW yaw."""
        m, ids, rng = self.m, self.ids, self.rng
        self.stage = []
        self.pan = []
        for k, s_ in enumerate(S.SIDES):
            back = rng.uniform(0, BASE_BACK) if RAND_BASE else 0.0
            side = rng.uniform(-BASE_SIDE, BASE_SIDE) if RAND_BASE else 0.0
            jx, jy = (rng.uniform(-BASE_JIT, BASE_JIT, 2) if RAND_BASE else (0.0, 0.0))
            dyaw = rng.uniform(-BASE_YAW, BASE_YAW) if RAND_BASE else 0.0
            sgn = 1.0 if k == 0 else -1.0  # left faces +x, right -x
            x = S.PAN_X[k] - sgn * back + jx
            y = S.PAN_Y[k] + side + jy
            yaw = S.YAW[k] + dyaw
            bid = m.body(f"{s_}stage").id
            m.body_pos[bid] = [x, y, 0]
            m.body_quat[bid] = yaw_quat(yaw)
            self.stage.append((x, y, yaw))
            self.pan.append((x, y))

    def _physics(self):
        """Per-episode physics randomization (BITIDY_CB_PHYS gains, joints, mass, mat): servo kp x U(0.8, 1.2),
        joint damping x U(0.7, 1.3), vessel mass (real cup ~25 g, bowl ~20 g), vessel friction x U(0.8, 1.2)."""
        m, ids, rng = self.m, self.ids, self.rng
        if id(m) not in _NOMINAL:  # MjModel takes no attributes: the nominal values per model, module level
            _NOMINAL[id(m)] = dict(gain=m.actuator_gainprm[:, 0].copy(), bias=m.actuator_biasprm[:, 1].copy(),
                                   damp=m.dof_damping.copy(), mass=m.body_mass.copy(), fric=m.geom_friction.copy())
        nm = _NOMINAL[id(m)]
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = nm["gain"], nm["bias"]
        m.dof_damping[:], m.body_mass[:], m.geom_friction[:] = nm["damp"], nm["mass"], nm["fric"]
        self.kp = {}
        if not RAND_PHYS:
            for s_ in S.SIDES:
                self.kp[s_] = np.array([m.actuator_gainprm[a, 0] for a in ids.act[s_]])
            return
        for s_ in S.SIDES:
            for a in ids.act[s_] + [ids.act_grip[s_]]:
                f = rng.uniform(0.8, 1.2)
                m.actuator_gainprm[a, 0] *= f
                m.actuator_biasprm[a, 1] *= f
            for dof in ids.dadr[s_]:
                m.dof_damping[dof] *= rng.uniform(0.7, 1.3)
            self.kp[s_] = np.array([m.actuator_gainprm[a, 0] for a in ids.act[s_]])
        for i, b in enumerate(ids.obj):
            m.body_mass[b] = rng.uniform(0.015, 0.03) if S.OBJ_TYPE[i] == 0 else rng.uniform(0.012, 0.03)
            f = rng.uniform(0.8, 1.2)
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b:
                    m.geom_friction[g, 0] = nm["fric"][g, 0] * f

    def _clear(self, x, y, r, pts):
        for bx, by, byaw in self.baskets:  # basket footprint (+ margin), in its frame
            c, s = math.cos(byaw), math.sin(byaw)
            u, v = c * (x - bx) + s * (y - by), -s * (x - bx) + c * (y - by)
            if abs(u) < S.IN_L / 2 + S.B_WALL + r + 0.015 and abs(v) < S.IN_W / 2 + S.B_WALL + r + 0.015:
                return False
        if self.rack and abs(x - S.RACK_XY[0]) < 0.065 + r + RACK_KEEP and S.RACK_XY[1] - 0.065 - r - RACK_KEEP < y < S.RACK_XY[1] + 0.25:  # room for the gripper beside the funnel
            return False
        for px, py, pr in pts:
            if math.hypot(x - px, y - py) < r + pr + 0.03:
                return False
        return True

    # ------------------------------------------------------------------ helpers
    def vessel(self, i):
        a = self.ids.obj_q[i]
        return self.d.qpos[a:a + 3].copy(), self.d.qpos[a + 3:a + 7].copy()

    def pan_xy(self, s):
        return self.d.xpos[self.ids.shoulder[s]][:2].copy()

    def arm_x(self, s):
        k = self.kin[s]
        return np.r_[self.d.qpos[k.qa], self.d.qpos[k.qs]]

    def zone(self, j, typ):
        bx, by, byaw = self.baskets[j]
        g = S.GEO[typ]
        u = float(os.environ.get("MJ_ZONE_CUP", -0.047)) if typ == 0 else float(os.environ.get("MJ_ZONE_BOWL", 0.032))  # nvcomp-dims (cb3_geo.env ZONE_CUP / ZONE_BOWL)
        return np.array([bx + u * math.cos(byaw), by + u * math.sin(byaw)])

    def dest(self, i, j):
        """(axis xy, bottom z of the placed vessel, carry bottom z) for vessel i into basket j (or the rack)."""
        axis, z, zc = self._dest0(i, j)
        if CARRY_CLEAR > 0 and not (self.rack and S.OBJ_TYPE[i] == 0):  # nvcomp-carryclear
            bx, by, byaw = self.baskets[j]
            cc_, ss_ = math.cos(byaw), math.sin(byaw)
            for o in range(6):
                if o == i:
                    continue
                c, q = self.vessel(o)
                u_, v_ = cc_ * (c[0] - bx) + ss_ * (c[1] - by), -ss_ * (c[0] - bx) + cc_ * (c[1] - by)
                if abs(u_) < S.IN_L / 2 + 0.02 and abs(v_) < S.IN_W / 2 + 0.02 and c[2] < 0.06 and tilt_of(q) < 0.5:
                    zc = max(zc, float(c[2]) + S.GEO[S.OBJ_TYPE[o]]["h"] + CARRY_CLEAR)
        return axis, z, zc

    def _dest0(self, i, j):
        typ = S.OBJ_TYPE[i]
        g = S.GEO[typ]
        if self.rack and typ == 0:
            # carry with the bottom over the funnel top (0.144), lower INTO the funnel (bottom 0.12: aligned with the
            # 53 mm bore, the jaws still above the funnel rim) before letting go, so the cup cannot jam in the throat
            return np.array(S.RACK_XY), float(__import__("os").environ.get("MJ_RACK_REL", 0.114)), 0.185  # carry: the tilted hanging cup cleared the funnel by only 1.7 mm at 0.170
        axis = self.zone(j, typ)
        z = 0.001 + S.B_FLOOR
        if CUP_BESIDE and typ == 0 and not self.rack:  # nvcomp-beside
            taken = any(o != i and S.OBJ_TYPE[o] == 0 and np.linalg.norm(self.vessel(o)[0][:2] - axis) < 0.045
                        and self.vessel(o)[0][2] < 0.06 for o in range(6))
            if taken:
                alt = self.zone(j, 1)
                bowl_due = any(S.OBJ_TYPE[o2] == 1 and j2 == j for o2, j2 in self.pairs)
                busy = any(o != i and np.linalg.norm(self.vessel(o)[0][:2] - alt) < 0.075 and self.vessel(o)[0][2] < 0.06 for o in range(6))
                if not bowl_due and not busy:
                    return alt, z, max(z, S.B_WALL_H) + 0.045
        for o in range(6):  # stack on same-type vessels already in the zone
            if o == i or S.OBJ_TYPE[o] != typ:
                continue
            c, _ = self.vessel(o)
            if np.linalg.norm(c[:2] - axis) < 0.045 and (TRIM_TOL <= 0 or c[2] < 0.06):  # nvcomp: resting, not carried
                axis, z = c[:2].copy(), max(z, c[2] + g["pitch"])
        return axis, z, max(z, S.B_WALL_H) + 0.045 + (TRIM_CARRY_UP if (TRIM_TOL > 0 and z > 0.006 and g["r_in"] - g["r_bot"] < TRIM_TG_MAX) else 0.0)

    def placed(self, i, j):
        c, q = self.vessel(i)
        typ = S.OBJ_TYPE[i]
        if self.rack and typ == 0:  # in the bore: down at the floor or on the cups already there, near upright
            return np.linalg.norm(c[:2] - np.array(S.RACK_XY)) < 0.012 and c[2] < 0.06 and tilt_of(q) < 0.35
        if tilt_of(q) > 0.35:
            return False
        bx, by, byaw = self.baskets[j]
        cc, ss = math.cos(byaw), math.sin(byaw)
        u, v = cc * (c[0] - bx) + ss * (c[1] - by), -ss * (c[0] - bx) + cc * (c[1] - by)
        r = S.GEO[typ]["r_bot"]
        return abs(u) < S.IN_L / 2 - r + 0.01 and abs(v) < S.IN_W / 2 - r + 0.01 and c[2] < 0.06

    # ------------------------------------------------------------------ run
    def run(self, video=None, record=None):
        m, d, ids = self.m, self.d, self.ids
        arms = {s: ArmRunner(self, s) for s in S.SIDES}
        self.arms = arms  # nvcomp coord: the coordinator reads the partner's plan
        for i, j in self.pairs:
            s = "L" if self.start[i][0] < 0.5 * (self.pan[0][0] + self.pan[1][0]) else "R"
            arms[s].tasks.append((i, j))
        frames, renderer = [], None
        if video:
            renderer = mujoco.Renderer(m, 360, 480)
        nsub = int(round(CTRL_DT / m.opt.timestep))
        t = 0.0
        self.row_owner = None
        self.token = None
        self.record = [] if record else None
        _bn = [m.body(b).name for b in range(m.nbody)]
        _side = [1 if n.startswith("L_") or n.startswith("Lcarriage") else (2 if n.startswith("R_") or n.startswith("Rcarriage") else 0) for n in _bn]
        self.aa = {"contact_steps": 0, "min_grip_d": 9.0, "pen": 0.0}
        while t < EP_T:
            for s, a in arms.items():
                a.step(t)
            for _ in range(nsub):
                for s in S.SIDES:  # gravity feed-forward on the arm servos (kp 998)
                    for k, aid in enumerate(ids.act[s]):
                        d.ctrl[aid] = arms[s].q_cmd[k] + d.qfrc_bias[ids.dadr[s][k]] / self.kp[s][k]
                mujoco.mj_step(m, d)
            t += CTRL_DT
            for _c in range(d.ncon):
                c_ = d.contact[_c]
                a_, b_ = _side[m.geom_bodyid[c_.geom1]], _side[m.geom_bodyid[c_.geom2]]
                if a_ and b_ and a_ != b_:
                    if "first" not in self.aa and os.environ.get("MJ_COORD", "0") == "1":  # nvcomp: diagnose
                        from . import coord as _coord  # noqa: PLC0415

                        self.aa["first"] = {"t": round(t, 2), "b": [_bn[m.geom_bodyid[c_.geom1]], _bn[m.geom_bodyid[c_.geom2]]],
                                            "ph": {s_: f"{arms[s_].stage}/{arms[s_].plan.at(t - arms[s_].t0)[0] if arms[s_].plan else '-'}" for s_ in S.SIDES},
                                            "caps": round(_coord.live_clear(arms), 4),
                                            "m": [s_ for s_ in S.SIDES if _coord.is_master(arms[s_])]}
                    self.aa["contact_steps"] += 1
                    self.aa["pen"] = max(self.aa["pen"], -float(c_.dist))
                    break
            _mv = [float(np.linalg.norm(d.qvel[ids.dadr[s_]])) > 0.15 or abs(float(d.qvel[ids.slide_d[s_]])) > 0.02
                   for s_ in S.SIDES]  # nvcomp: concurrency / smoothness (arm joints or the slide moving)
            self.aa["both_mv"] = self.aa.get("both_mv", 0) + int(all(_mv))
            self.aa["any_mv"] = self.aa.get("any_mv", 0) + int(any(_mv))
            for _k, s_ in enumerate(S.SIDES):  # nvcomp smoothness: stops (moving -> still >= 5 steps) while working
                _wk = arms[s_].stage not in ("idle", "park", "parked") and not arms[s_].done
                _sc = self.aa.setdefault("_still", {}).get(s_, 0)
                if _mv[_k]:
                    if _sc >= 5 and self.aa.setdefault("_was", {}).get(s_):
                        self.aa["stops"] = self.aa.get("stops", 0) + 1
                    self.aa["_still"][s_] = 0
                    self.aa.setdefault("_was", {})[s_] = True
                elif _wk:
                    if _sc == 0:  # the arm just stopped: which plan segment
                        _a = arms[s_]
                        self.aa["_stopseg"] = self.aa.get("_stopseg", {})
                        self.aa["_stopseg"][s_] = f"{_a.stage}/{_a.plan.at(t - _a.t0)[0] if _a.plan else '-'}"
                    self.aa["_still"][s_] = _sc + 1
                    self.aa["still_work"] = self.aa.get("still_work", 0) + 1
                    if _sc + 1 == 5:  # counts as a stop: attribute it
                        _k2 = self.aa.get("_stopseg", {}).get(s_, "?")
                        self.aa.setdefault("stopseg", {})[_k2] = self.aa.setdefault("stopseg", {}).get(_k2, 0) + 1
                    if _sc + 1 >= 5:
                        _k2 = self.aa.get("_stopseg", {}).get(s_, "?")
                        self.aa.setdefault("stilseg", {})[_k2] = self.aa.setdefault("stilseg", {}).get(_k2, 0) + 1
                if _wk:
                    self.aa["work"] = self.aa.get("work", 0) + 1
            self.aa["min_grip_d"] = min(self.aa["min_grip_d"], float(np.linalg.norm(d.xpos[ids.gripper["L"]] - d.xpos[ids.gripper["R"]])))
            # blown-up physics (NaN / a vessel launched off the desk): the episode is a failure, stop it now (the
            # planner would otherwise solve IK on NaN states forever)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number                     or any(abs(d.qpos[a + 2]) > 1.0 or np.abs(d.qpos[a:a + 2]).max() > 2.0 for a in ids.obj_q):
                self.unstable = True
                break
            if self.record is not None:  # one frame per control step (30 Hz) for the Isaac replay renderer
                fr = {}
                for s_ in S.SIDES:
                    fr[s_ + "_q"] = np.r_[d.qpos[ids.qadr[s_]], d.qpos[ids.grip_q[s_]], d.qpos[ids.slide_q[s_]]]
                    fr[s_ + "_cmd"] = np.r_[arms[s_].q_cmd, d.ctrl[ids.act_grip[s_]], d.ctrl[ids.act_slide[s_]]]
                    fr[s_ + "_phase"] = arms[s_].plan.at(t - arms[s_].t0)[0] if arms[s_].plan is not None else "idle"
                    fr[s_ + "_grip_pos"] = d.xpos[ids.gripper[s_]].copy()  # for the Isaac FK alignment check
                fr["obj"] = np.array([d.qpos[a:a + 7] for a in ids.obj_q])
                self.record.append(fr)
            if renderer is not None and int(round(t / CTRL_DT)) % 2 == 0:
                renderer.update_scene(d, camera="top")
                img = renderer.render().copy()
                if self.rack and os.environ.get("MJ_VIDEO_RACK", "0") == "1":  # + a close-up of the rack mouth (nudge work)
                    cam = mujoco.MjvCamera()
                    cam.lookat[:] = (S.RACK_XY[0], S.RACK_XY[1], 0.12)
                    cam.distance, cam.azimuth, cam.elevation = 0.42, float(os.environ.get("MJ_RACK_AZ", 200)), -28.0
                    renderer.update_scene(d, camera=cam)
                    img = np.concatenate([img, renderer.render().copy()], 1)
                frames.append(img)
            if all(a.done for a in arms.values()):
                break
        self.aa.pop("_still", None)
        self.aa.pop("_was", None)
        self.aa.pop("_stopseg", None)
        res = {"pairs": self.pairs, "t": round(t, 2), "arms": {}, "aa": self.aa}
        if os.environ.get("MJ_COORD", "0") == "1":
            from . import coord as _coord  # noqa: PLC0415

            res["coord"] = _coord.pop_stats()
            res["coord_log"] = getattr(self, "_clog", [])
        ok_all = not getattr(self, "unstable", False)
        if not ok_all:
            res["unstable"] = True
        for s, a in arms.items():
            oks = [bool(np.isfinite(d.qpos).all()) and self.placed(i, j) for i, j in a.tasks]
            res["arms"][s] = {"tasks": a.tasks, "ok": oks, "fail": a.fail, "retries": a.retries, "t_done": a.t_done,
                              "nudges": a.nudge_log}
            ok_all &= all(oks)
        res["ok"] = bool(ok_all)
        if record and ok_all:  # successful episodes only
            rec = self.record
            np.savez_compressed(record, **{k: np.stack([f[k] for f in rec]) for k in rec[0] if not k.endswith("_phase")},
                                **{k: np.array([f[k] for f in rec]) for k in rec[0] if k.endswith("_phase")},
                                baskets=np.array(self.baskets), stages=np.array(self.stage), rack=np.array(S.RACK_XY if self.rack else (np.nan, np.nan)),
                                pairs=np.array(self.pairs), obj_type=np.array(S.OBJ_TYPE), slide_mirror=np.array(1),
                                meta=json.dumps({"dt": CTRL_DT, "rack": self.rack, "pan_x": S.PAN_X, "base_z": S.BASE_Z,
                                                 "frames": "desk z=0; Isaac TABLE_TOP 0.032"}))
        if frames and (self.video_all or not ok_all):
            import imageio.v2 as iio  # noqa: PLC0415

            iio.mimwrite(video, frames, fps=15)
        return res


class ArmRunner:
    """Per-arm task queue: plan pick -> execute -> check -> plan place -> execute -> check -> next; park at the end."""

    MAX_RETRY = 2

    def __init__(self, ep, side):
        self.ep, self.s = ep, side
        self.kin = ep.kin[side]
        self.tasks, self.k, self.retries = [], 0, 0
        self.fail = []
        self.plan, self.t0, self.stage = None, 0.0, "idle"
        self.q_cmd = HOME.copy()
        self.done, self.t_done = False, None
        self.grip = P.GRIP_OPEN
        self.track, self.lost = {}, None
        self.pert_id, self.pert_n, self.pert_ok = 0, 0, set()
        self.nudges, self.nudge_log = 0, []

    # current command from the plan
    def _apply(self, t):
        name, x = self.plan.at(t - self.t0)
        d, ids = self.ep.d, self.ep.ids
        xa = self.ep.arm_x(self.s)
        e = float(np.abs(xa[:5] - self.q_cmd).max()) if self.plan is not None else 0.0
        self.track[name] = max(self.track.get(name, 0.0), e)
        if self.stage in ("home", "park") and self.ep.token == self.s:  # leaving the shared area: hand the token over
            # as soon as the tip is clearly back on this arm's side (agent audit 11/22: releasing at place-done let the
            # arms lock together; never releasing after exhausted retries starved the other arm until the time-out)
            mid = 0.5 * (self.ep.pan[0][0] + self.ep.pan[1][0])
            tx = self.kin.fk(xa)[0][0]
            if (tx < mid - TOKEN_MARGIN) if self.s == "L" else (tx > mid + TOKEN_MARGIN):
                self.ep.token = None
        am = getattr(self, "_aim", None)
        if am is not None and (self.stage != "place" or am["k"] != self.k):
            am = self._aim = None
        if am is not None and name in ("align", "settle", "lower", "open", "free", "up") and "tip_h" in am:
            if am["sup"] is not None and not am["rel"]:
                cs_, qs_ = self.ep.vessel(am["sup"])
                if cs_[2] < 0.06 and tilt_of(qs_) < 0.3:
                    am["axis"], am["rim"] = np.array(cs_[:2], float), float(cs_[2] + am["gr"])
            cv, _ = self.ep.vessel(am["i"])
            cxy = np.array(cv[:2], float)
            ev = cxy - am["axis"]
            if am.get("kc") is not None:  # nvcomp-stackkick: servo to the point from which the release swing ends on the axis
                h_ = cxy - self.kin.fk(xa)[0][:2]
                n_ = float(np.linalg.norm(h_))
                if n_ > 1e-4:
                    h_ = h_ / n_
                    ev = ev - (am["kc"][0] * h_ + am["kc"][1] * np.array([-h_[1], h_[0]]))
            ne = float(np.linalg.norm(ev))
            if name in ("settle", "lower") and not am["rel"] and (name == "settle" or am["trig"]):
                vv = float(np.linalg.norm(cxy - am["cp"])) / CTRL_DT if am["cp"] is not None else 9.0
                am["cp"] = cxy
                stp = -TRIM_K * CTRL_DT * (np.r_[ev, cv[2] - (am["rim"] + TRIM_HOVER)] if not am["trig"] else np.r_[ev, 0.0])
                ns = float(np.linalg.norm(stp))
                if ns > TRIM_V * CTRL_DT:
                    stp *= TRIM_V * CTRL_DT / ns
                dn = am["d"] + stp
                nd = float(np.linalg.norm(dn))
                am["d"] = dn if nd < 0.02 else dn * (0.02 / nd)
                am["d"][2] = float(np.clip(am["d"][2], -0.004, 0.014))
                if name == "settle" and not am["trig"]:
                    if am["e0"] is None:
                        am["e0"] = ne
                        self._trim["e"].append(round(ne, 4))
                    am["th"] += CTRL_DT
                    if (ne < am["tol"] and vv < TRIM_V_GO and cv[2] > am["rim"] + 0.003) or am["th"] >= TRIM_TMAX:
                        am["trig"] = True  # plunge now
                        self._trim["e"].append(round(ne, 4))
                        if getattr(self, "_gate_plan", None) is self.plan and hasattr(self, "_gate_done"):
                            # Isaac oracle: no convergence gate before this lowering (the arm must not wait and drift)
                            self._gate_done.update(k_ for k_, sg in enumerate(self.plan.segs) if sg[0] == "lower")
                    else:
                        self.t0 += CTRL_DT  # hover: hold the plan clock
                        self._trim["n"] += 1
            elif name == "open" and not am["ochk"]:
                # at the release pose, before the jaws open: keep correcting; open only with the bottom in the mouth
                stp = -TRIM_K * CTRL_DT * np.r_[ev, 0.0]
                ns = float(np.linalg.norm(stp))
                if ns > TRIM_V * CTRL_DT:
                    stp *= TRIM_V * CTRL_DT / ns
                dn = am["d"] + stp
                nd = float(np.linalg.norm(dn))
                am["d"] = dn if nd < 0.02 else dn * (0.02 / nd)
                if x[6] > P.GRIP_CLOSED + 1e-5:  # the plan clock runs (Isaac: the open gate let go)
                    inside = ne <= am["tin"] + 0.0005 and (am["above"] or cv[2] < am["rim"] + 0.004)
                    am["to"] = am.get("to", 0.0) + CTRL_DT
                    if inside:
                        am["ochk"] = am["rel"] = True
                        self._trim["o"].append(round(ne, 4))
                    elif am["to"] < TRIM_T_IN:
                        self.t0 += CTRL_DT  # not yet: hold the jaws closed
                    elif am["up"] < TRIM_RETRY:
                        am["up"] += 1
                        self._trim["o"].append(round(ne, 4))
                        self._trim_back(t)
                        name, x = self.plan.at(0.0)
                    else:
                        am["ochk"] = am["rel"] = True
                        self._trim["o"].append(round(ne, 4))
            if float(np.linalg.norm(am["d"])) > 1e-5:
                tip_p, R_p = self.kin.fk(np.array(x[:6], float))
                xs, _, _ = self.kin.ik(tip_p + am["d"], R_p, am["xs"] if am["xs"] is not None else np.array(x[:6], float),
                                       q_pref=x[5], w_q=30.0)
                am["xs"] = np.array(xs, float)
                x = np.r_[xs, x[6]]
        if self.stage == "place" and name == "up" and getattr(self, "rel", None) and self.rel["tries"] < 2:
            c, _ = self.ep.vessel(self.rel["i"])
            tip_now, _ = self.kin.fk(xa)
            if am is not None and "tip_h" in am and c[2] > self.rel["z"] + 0.012 and np.linalg.norm(c[:2] - tip_now[:2]) < 0.06:
                self.rel["tip"] = self.rel["tip"] + am["d"]  # the unhook returns to the corrected release point
                self._aim = None
            if c[2] > self.rel["z"] + 0.012 and np.linalg.norm(c[:2] - tip_now[:2]) < 0.06:  # hooked on the fixed jaw
                self._plan_unhook(t)
                name, x = self.plan.at(0.0)
        if self.stage in ("carry", "place") and name in ("raise", "carry", "align", "lower") and self.lost is None:
            i, _ = self.tasks[self.k]
            if not self._held(i, 0.05):
                self.lost = (name, round(t, 2))
        self.q_cmd = x[:5]
        d.ctrl[ids.act_slide[self.s]] = x[5]
        d.ctrl[ids.act_grip[self.s]] = x[6]
        return name

    def step(self, t):
        ep = self.ep
        if self.plan is not None and t - self.t0 < self.plan.T:
            self._apply(t)
            return
        # plan finished (or none yet): decide the next stage
        if self.plan is not None:
            self._apply(t)
        if self.stage in ("idle",):
            if self.k < len(self.tasks):
                if not TOKEN_ON or ep.token in (None, self.s):  # one arm works in the shared area at a time
                    ep.token = self.s
                    self._plan_pick(t)
                elif PREP and getattr(self, "prepped", None) != self.k:  # user 11/22: two-arm interplay - while the
                    # other arm works, run the slide to this task's position and turn / raise to a ready pose on
                    # this arm's own side, so it can go straight in when the token comes
                    self._plan_prep(t)
                else:
                    self._plan_hold(t)
            else:
                self._plan_park(t)
        elif self.stage == "home":  # back home after a task: hand the token over
            if ep.token == self.s:
                ep.token = None
            self.stage = "idle"
            self._plan_hold(t)
        elif self.stage == "pick":
            i, j = self.tasks[self.k]
            c, _ = ep.vessel(i)
            if c[2] > 0.015 + self.z_pick and self._held(i):
                if self.pert_id:  # the offset grasp held anyway: a valid demonstration, not a perturbation
                    self.pert_ok.add(self.pert_id)
                    self.pert_id = 0
                self._plan_place(t)
            else:
                tip, _ = self.kin.fk(ep.arm_x(self.s))
                self._retry(t, f"miss(dz={c[2]-self.z_pick:+.3f},dxy={np.linalg.norm(c[:2]-tip[:2]):.3f},"
                               f"ik={self.ik_err[0]*1000:.1f}mm/{math.degrees(self.ik_err[1]):.0f}deg,typ={S.OBJ_TYPE[i]})")
        elif self.stage == "wait_row":
            self._plan_place(t)
        elif self.stage == "carry":  # above the place: re-aim from the measured grip, then lower
            self._plan_place(t, arrive=True)
        elif self.stage == "place":
            ep.row_owner = None if ep.row_owner == self.s else ep.row_owner
            i, j = self.tasks[self.k]
            if NUDGE and ep.rack and S.OBJ_TYPE[i] == 0 and not ep.placed(i, j) and self.nudges < NUDGE_MAX:
                c, q = ep.vessel(i)
                if np.linalg.norm(c[:2] - np.array(S.RACK_XY)) < 0.05 and c[2] > 0.035:  # wedged at the funnel mouth
                    self._plan_nudge(t, i)
                    return
            self.nudges = 0
            if not ep.placed(i, j):
                c, q = ep.vessel(i)
                bx, by, byaw = ep.baskets[j]
                cc, ss = math.cos(byaw), math.sin(byaw)
                uu, vv = cc * (c[0] - bx) + ss * (c[1] - by), -ss * (c[0] - bx) + cc * (c[1] - by)
                trk = {k: round(v, 2) for k, v in self.track.items() if v > 0.08}
                self.fail.append(f"not_placed(u={uu:+.3f},v={vv:+.3f},z={c[2]:.3f},tilt={tilt_of(q):.2f},typ={S.OBJ_TYPE[i]},"
                                 f"lost={self.lost},trk={trk})")
                if REPLACE > 0 and getattr(self, "replaces", 0) < REPLACE and tilt_of(q) < REPLACE_TILT and c[2] < 0.12:  # nvcomp-replace
                    self.replaces = getattr(self, "replaces", 0) + 1
                    self.lost = None
                    self.stage = "idle"  # same task again: pick it where it sits now
                    self._plan_open_up(t)
                    return
            self.replaces = 0
            self.lost = None
            self.k += 1
            self.retries = 0
            self._plan_park(t)
            self.stage = "home"  # the token is released in _apply once the tip is back on this arm's own side
        elif self.stage == "park":
            if ep.token == self.s:
                ep.token = None
            self.done, self.t_done = True, round(t, 2)
            self.stage = "parked"

    def _held(self, i, tol=0.06):
        c, _ = self.ep.vessel(i)
        tip, _ = self.kin.fk(self.ep.arm_x(self.s))
        return np.linalg.norm(c[:2] - tip[:2]) < tol and c[2] > tip[2] - 0.08

    def _retry(self, t, why):
        self.pert_id = 0  # the open-up and the regrasp after a perturbed miss are the recovery (normal labels)
        self.fail.append(why)
        self.retries += 1
        if self.retries > self.MAX_RETRY:
            self.k += 1
            self.retries = 0
        self.stage = "idle"
        self._plan_open_up(t)

    def _x_pref(self, xy):
        """Slide preference: bring the point to the carriage's lateral offset where the reach is comfortable."""
        pan = self.ep.pan_xy(self.s) - np.array([0, self.ep.d.qpos[self.kin.qs] * (1 if self.s == "L" else -1)])
        lat = xy[1] - pan[1]  # env y relative to the slide's zero position
        sgn = 1 if self.s == "L" else -1  # right stage: local y = -env y
        # user 11/22: never fold the arm over a vessel close to the base - run the slide toward the END so the vessel
        # sits at a comfortable reach (REACH_PREF from the pan axis, diagonally), grasp, then slide back to place
        dx = abs(xy[0] - pan[0])
        if dx >= REACH_PREF:
            return float(np.clip(sgn * lat, -S.SLIDE_MAX, S.SLIDE_MAX))  # far enough: bring it in front
        off = math.sqrt(REACH_PREF ** 2 - dx ** 2)
        best = None
        for q in (sgn * lat - off, sgn * lat + off, sgn * lat):
            qc = float(np.clip(q, -S.SLIDE_MAX, S.SLIDE_MAX))
            dist = math.hypot(dx, sgn * lat - qc)
            score = abs(dist - REACH_PREF)
            if best is None or score < best[0] - 1e-4:
                best = (score, qc)
        return best[1]

    def _seeds(self, xy):
        q = self._x_pref(xy)
        return [np.r_[HOME, q], np.array([0.0, 0.5, 0.3, 1.0, 0.0, q]), np.array([0.6, 0.6, 0.2, 0.9, 0.0, q]),
                np.array([-0.6, 0.6, 0.2, 0.9, 0.0, q])]

    def _pick_clear(self, x, tip, R, i):
        """Open gripper (blades + camera mount) clearance at the grasp pose and along the descent (hover, mid)."""
        tgt = self.ep.ids.obj[i]
        worst = self.kin.clearance(x, P.GRIP_OPEN, target=tgt)
        for dz in (0.03, 0.06):
            xh, _, _ = self.kin.ik(tip + np.array([0, 0, dz]), R, x, q_pref=x[5], w_q=30.0)
            worst = min(worst, self.kin.clearance(xh, P.GRIP_OPEN, target=tgt))
        return P.CLR_W * 1000 * max(0.0, P.CLR_MIN - worst)

    def _place_cost(self, i, j, c, tip, R, x):
        """The grasp fixes how the vessel sits in the gripper; the camera-on-top 5-joint arm must also REACH the
        place pose with it (else the place falls back to a 30-45 deg off pose). Cost = PLACE_W x the best rotation
        error (deg) over a few turns about the vertical at the destination (vessel upright, aim height)."""
        if PLACE_W <= 0 or (self.ep.rack and S.OBJ_TYPE[i] == 0):
            return 0.0
        axis, z_place, z_carry = self.ep.dest(i, j)
        rel = tip - c  # tip relative to the vessel bottom centre (vessel upright on the desk)
        pan = np.array(self.ep.pan_xy(self.s))
        best = 1e9
        for dz in PLACE_DYAW:
            cz, sz = math.cos(dz), math.sin(dz)
            Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
            tip_d = np.r_[axis, z_carry] + Rz @ rel
            R_d = Rz @ R
            xd, _, er = self.kin.ik(tip_d, R_d, x, q_pref=self._x_pref(axis), w_q=P.PREF_WQ)
            Rk = self.kin.fk(xd)[1]
            up = math.degrees(math.asin(np.clip(Rk[2, 1], -1, 1)))
            best = min(best, math.degrees(er) + max(0.0, P.CAM_UP_MIN - up))
            if best < 3:
                break
        return PLACE_W * best

    def _plan_pick(self, t):
        ep = self.ep
        i, j = self.tasks[self.k]
        c, q = ep.vessel(i)
        typ = S.OBJ_TYPE[i]
        pan = ep.pan_xy(self.s)
        pan0 = pan.copy()  # pan axis at slide 0 (for the side of the rim) - the slide only moves it along y
        x_now = np.r_[ep.arm_x(self.s)]
        qp = self._x_pref(c[:2])
        self.kin.sync(ep.d.qpos)
        self.pert_id = 0
        if PERTURB > 0 and self.retries == 0 and _PRNG.random() < PERTURB:
            ang, dist = _PRNG.uniform(-math.pi, math.pi), _PRNG.uniform(*PERTURB_D)
            c = c + np.array([dist * math.cos(ang), dist * math.sin(ang), 0.0])
            self.pert_n += 1
            self.pert_id = self.pert_n
        xg, e_p, e_r, az, tip, R, _ = P.best_pose(self.kin, lambda a: P.grasp_frame(c, q, typ, pan0, *a)[:2] + (None,),
                                                 x_now, qp, self._seeds(c[:2]), to_arm=pan0 - c[:2], cands=P.PICK_CANDS,
                                                 clear=lambda x, tip_, R_, _e: self._pick_clear(x, tip_, R_, i)
                                                 + self._place_cost(i, j, c, tip_, R_, x))
        hover = tip + np.array([0, 0, 0.06])
        xh, _, _ = self.kin.ik(hover, R, xg, q_pref=xg[5], w_q=30.0)
        self.z_pick = c[2]
        pl = P.Plan()
        a = np.r_[x_now, P.GRIP_OPEN]
        T, fn = P.joint_seg(a, np.r_[xh, P.GRIP_OPEN])
        pl.add("approach", T, fn)
        T, fn, xe = P.cart_seg(self.kin, xh, hover, tip, R, P.GRIP_OPEN)
        if CLOSE_EARLY > 0:  # nvcomp smoothness: the jaws start closing over the last CLOSE_EARLY of the descent
            g_mid = P.GRIP_OPEN + (P.GRIP_CLOSED - P.GRIP_OPEN) * CLOSE_PART
            fd = fn
            fn = lambda s, fd=fd: np.r_[fd(s)[:6], P.GRIP_OPEN + (g_mid - P.GRIP_OPEN) * P.quintic(max(0.0, (s - 1 + CLOSE_EARLY) / CLOSE_EARLY))]  # noqa: E731
            pl.add("descend", T, fn)
            pl.add("close", CLOSE_T, lambda s, xe=xe: np.r_[xe, g_mid + (P.GRIP_CLOSED - g_mid) * P.quintic(s)])
        else:
            pl.add("descend", T, fn)
            pl.add("close", CLOSE_T, lambda s, xe=xe: np.r_[xe, P.GRIP_OPEN + (P.GRIP_CLOSED - P.GRIP_OPEN) * P.quintic(s)])
        if SETTLE_T > 0:
            pl.add("settle", SETTLE_T, lambda s, xe=xe: np.r_[xe, P.GRIP_CLOSED])
        T, fn, xl = P.cart_seg(self.kin, xe, tip, tip + np.array([0, 0, 0.07]), R, P.GRIP_CLOSED)
        pl.add("lift", T, fn)
        self.R_grasp, self.tip_grasp, self.x_lift = R, tip, xl
        self.plan, self.t0, self.stage = pl, t, "pick"
        self.ik_err = (e_p, e_r)

    def _plan_place(self, t, arrive=False):
        P.KNOT_CHECK["on"] = S.PRB  # end-pose check on the carry / align / lower knots (place only)
        try:
            return self._plan_place_impl(t, arrive)
        finally:
            P.KNOT_CHECK["on"] = False

    def _plan_place_impl(self, t, arrive=False):
        """Two steps. Carry (arrive=False): raise, then a level carry to above the place. Arrive: re-measure how the
        vessel hangs in the jaws now (it may have swung while carrying), aim from that (basket: upright, centred;
        rack: keep the tilt), short align move, lower, open, free the fixed jaw, up."""
        ep = self.ep
        i, j = self.tasks[self.k]
        if ROW_MUTEX and not arrive and ep.row_owner not in (None, self.s):  # the other arm is placing: wait on our side
            self.stage = "wait_row"
            x_now = ep.arm_x(self.s)
            pl = P.Plan()
            pl.add("wait", 0.2, lambda s, x=np.r_[x_now, P.GRIP_CLOSED]: x)
            self.plan, self.t0 = pl, t
            return
        ep.row_owner = self.s
        c, q = ep.vessel(i)
        x_now = ep.arm_x(self.s)
        tip_now, R_now = self.kin.fk(x_now)
        Rv = np.zeros(9)
        mujoco.mju_quat2Mat(Rv, q)
        Rv = Rv.reshape(3, 3)
        R_gv = R_now.T @ Rv  # held vessel frame in the gripper frame
        p_gv = R_now.T @ (c - tip_now)  # vessel bottom centre in the gripper frame
        axis, z_place, z_carry = ep.dest(i, j)
        self._aim = None
        if (TRIM_TOL > 0 and arrive and z_place > 0.006 and not (ep.rack and S.OBJ_TYPE[i] == 0)
                and S.GEO[S.OBJ_TYPE[i]]["r_in"] - S.GEO[S.OBJ_TYPE[i]]["r_bot"] < TRIM_TG_MAX):
            g_ = S.GEO[S.OBJ_TYPE[i]]
            tg = float(g_["r_in"] - g_["r_bot"])  # how far off the axis the bottom still enters the mouth
            self._aim = {"k": self.k, "i": i, "axis": np.array(axis[:2], float), "z_place": float(z_place),
                         "rim": float(z_place - g_["pitch"] + g_["rim"]), "tol": max(TRIM_TOL, 0.4 * tg), "tin": tg - 0.001,
                         "up": 0, "d": np.zeros(3), "xs": None, "sup": None, "gr": float(g_["rim"])}
            self._aim["kc"] = REL_COMP.get(("c" if S.OBJ_TYPE[i] == 0 else "b") + "s")  # nvcomp-stackkick
            if self._aim["kc"] is not None:
                self._aim["tol"], self._aim["tin"] = TRIM_TOL_KC, TRIM_TIN_KC
            for o_ in range(6):  # the vessel it is stacked on: followed live (it gets nudged by mm while we aim)
                if o_ != i and S.OBJ_TYPE[o_] == S.OBJ_TYPE[i] and np.linalg.norm(self.ep.vessel(o_)[0][:2] - self._aim["axis"]) < 0.002:
                    self._aim["sup"] = o_
            self._trim = {"k": self.k, "n": 0, "e": [], "o": []}
        # stacking onto a vessel: release higher so the long soft moving blade (reaches ~33 mm below the held rim)
        # stays above the lower vessel's rim; the vessel drops ~2 cm and self-centres in the cone (agent audit 11/22)
        if ep.rack and not (S.OBJ_TYPE[i] == 0):  # rack mode: a carry line passing near the rack must clear its funnel
            # (top 0.144) - bowls were carried at ~0.075 straight through it and knocked off (6 of 22 rack-mode fails)
            c0 = np.array(self.ep.vessel(i)[0][:2])
            a, b, rk = c0, np.array(axis), np.array(S.RACK_XY)
            ab = b - a
            tt = float(np.clip((rk - a) @ ab / max(ab @ ab, 1e-9), 0.0, 1.0))
            if np.linalg.norm(a + tt * ab - rk) < RACK_AVOID_R:
                z_carry = max(z_carry, RACK_CLEAR_Z)
        stack_up = (STACK_UP_BOWL if S.OBJ_TYPE[i] == 1 else STACK_UP) if (z_place > 0.006 and not (ep.rack and S.OBJ_TYPE[i] == 0)) else 0.0  # nvcomp-stackkick
        yaw_v = math.atan2(Rv[1, 0], Rv[0, 0])
        to_rack = ep.rack and S.OBJ_TYPE[i] == 0
        pan = ep.pan_xy(self.s)

        def make(az):  # basket: vessel UPRIGHT (undo the hang tilt); rack: keep its tilt (user 11/22: a slightly
            # tilted cup slides into the funnel). Turned about the vertical by az.
            a = yaw_v + az
            Rv_d = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            if to_rack:  # user 11/22: tilt the cup ~20 deg and let it go at the funnel mouth, off-centre toward the
                # arm; its bottom points into the funnel and it slides down by itself (no precise centring)
                d = pan - axis
                d = np.r_[d / max(np.linalg.norm(d), 1e-6), 0.0]
                k = np.cross([0, 0, 1.0], d)  # tilt axis: the cup top leans toward the arm
                Rt = np.zeros(9)
                qt = np.zeros(4)
                mujoco.mju_axisAngle2Quat(qt, k, -RACK_TILT)
                mujoco.mju_quat2Mat(Rt, qt)
                Rv_d = Rt.reshape(3, 3) @ Rv_d
                bottom = np.r_[axis + d[:2] * RACK_OFF, RACK_REL_Z]
                R = Rv_d @ R_gv.T
                return bottom + np.r_[0, 0, z_carry - RACK_REL_Z] - R @ p_gv, R, bottom - R @ p_gv
            R = Rv_d @ R_gv.T
            ax_ = axis
            kc_ = REL_COMP.get(("c" if S.OBJ_TYPE[i] == 0 else "b") + ("s" if z_place > 0.006 else "f"))
            if kc_ is not None:  # nvcomp-stackkick
                h_ = (R @ p_gv)[:2]
                n_ = float(np.linalg.norm(h_))
                if n_ > 1e-4:
                    h_ = h_ / n_
                    ax_ = np.array(axis[:2], float) + kc_[0] * h_ + kc_[1] * np.array([-h_[1], h_[0]])
            # basket / stack: let go just above the support (no pressing down)
            return np.r_[ax_, z_carry] - R @ p_gv, R, np.r_[ax_, z_place + PLACE_UP + stack_up] - R @ p_gv

        qp = self._x_pref(axis) if not arrive else x_now[5]
        self.kin.sync(ep.d.qpos)
        tgt_b = ep.ids.obj[i]

        def clear_rel(x, tip, R_, tip_rel):  # aim pose (closed, holding) and the whole release motion with the
            # gripper at REL_OPEN: release pose, after the inward 'free' move and up the 'up' lift (user 11/23: the basket
            # does not move, but blades touching it hold the arm / gripper back)
            xr, _, _ = self.kin.ik(tip_rel, R_, x, q_pref=x[5], w_q=30.0)
            worst = min(self.kin.clearance(xr, REL_OPEN, target=tgt_b), self.kin.clearance(x, P.GRIP_CLOSED, target=tgt_b))
            inw = np.r_[axis - tip_rel[:2], 0.0]
            inw = inw / max(np.linalg.norm(inw), 1e-6) * 0.010
            for dp in (inw, inw + np.array([0, 0, 0.03]), inw + np.array([0, 0, 0.06])):
                xk, _, _ = self.kin.ik(tip_rel + dp, R_, xr, q_pref=xr[5], w_q=30.0)
                worst = min(worst, self.kin.clearance(xk, REL_OPEN, target=tgt_b))
            return P.CLR_W * 1000 * max(0.0, P.CLR_MIN - worst)

        xc, e_p, e_r, az, tip_c, R, tip_l = P.best_pose(self.kin, make, x_now, qp, self._seeds(axis), to_arm=pan - axis,
                                                        clear=clear_rel)
        if to_rack:  # the IK steers the fixed tip; with a rotation residual the cup bottom swings through the ~13 cm
            # lever R @ p_gv (agent audit 11/22: bottom 23-38 mm off the bore). Correct the tip targets so the BOTTOM
            # lands on target with the rotation the arm actually reaches (2-3 fixed-point iterations)
            b_c = tip_c + R @ p_gv  # fixed target: bottom at the carry / align pose
            off_l = tip_l - tip_c  # release = straight below
            cmd = tip_c.copy()
            for _ in range(4):
                pt, Rk = self.kin.fk(xc)
                dlt = b_c - (pt + Rk @ p_gv)
                if np.linalg.norm(dlt) < 0.002:
                    break
                cmd = cmd + dlt
                xc, e_p, e_r = self.kin.ik(cmd, R, xc, q_pref=xc[5])
            pt, Rk = self.kin.fk(xc)
            self.rack_bottom_err = float(np.linalg.norm(b_c - (pt + Rk @ p_gv)))
            tip_c, tip_l = cmd, cmd + off_l
        self.ik_err_place = (e_p, e_r)
        pl = P.Plan()
        if not arrive:
            tip_up = np.r_[tip_now[:2], tip_c[2]]
            T, fn, xu0 = P.cart_seg(self.kin, x_now, tip_now, tip_up, R_now, P.GRIP_CLOSED)
            pl.add("raise", T, fn)
            # user 11/22: after the grasp pull the arm back toward the body first, then swing over in a curve
            # (Bezier control point RETRACT m back toward the pan axis from the lift point, a little higher)
            pan_now = np.array(ep.pan_xy(self.s))
            back = np.r_[pan_now - tip_up[:2], 0.0]
            back = back / max(np.linalg.norm(back), 1e-6)
            p0, x0c = tip_up, xu0
            if RETRACT > 0:  # an explicit pull back toward the arm first (agent audit 11/23: the Bezier bulge alone
                # was only 2-3 cm), then a curved swing to the place
                p0 = tip_up + back * RETRACT + np.array([0.0, 0.0, RETRACT_UP])
                T, fn, x0c = P.cart_seg(self.kin, xu0, tip_up, p0, R_now, P.GRIP_CLOSED)
                pl.add("retract", T, fn)
            fz = getattr(self, "fly_z", None)  # nvcomp coord: fly-over variant - the carry runs at tip height fz
            # (over the other arm's wrist at the basket row) and descends only over the place
            if fz is not None and fz > tip_c[2] + 0.01:
                pl = P.Plan()
                tip_up = np.r_[tip_now[:2], fz]
                T, fn, xu0 = P.cart_seg(self.kin, x_now, tip_now, tip_up, R_now, P.GRIP_CLOSED)
                pl.add("raise", T, fn)
                p0, x0c = tip_up, xu0
                if RETRACT > 0:
                    p0 = tip_up + back * RETRACT
                    T, fn, x0c = P.cart_seg(self.kin, xu0, tip_up, p0, R_now, P.GRIP_CLOSED)
                    pl.add("retract", T, fn)
                top = np.r_[tip_c[:2], fz]
                via = 0.5 * (p0 + top) + back * CURVE_BULGE if CURVE_BULGE > 0 else None
                T, fn, xt = P.carry_seg(self.kin, x0c, p0, top, R_now, R, xc[5], P.GRIP_CLOSED, n=20, via=via)
                pl.add("carry", T, fn)
                T, fn, _ = P.cart_seg(self.kin, xt, top, tip_c, R, P.GRIP_CLOSED)
                pl.add("fly_down", T, fn)
                self.plan, self.t0, self.stage = pl, t, "carry"
                return
            via = 0.5 * (p0 + tip_c) + back * CURVE_BULGE + np.array([0.0, 0.0, 0.01]) if CURVE_BULGE > 0 else None
            T, fn, _ = P.carry_seg(self.kin, x0c, p0, tip_c, R_now, R, xc[5], P.GRIP_CLOSED, n=20, via=via)
            pl.add("carry", T, fn)
            self.plan, self.t0, self.stage = pl, t, "carry"
            return
        T, fn, xa = P.carry_seg(self.kin, x_now, tip_now, tip_c, R_now, R, x_now[5], P.GRIP_CLOSED, n=12 if to_rack else 6,
                                t_min=ALIGN_T_RACK if to_rack else 0.3)  # rack: turning the hanging cup to the release tilt
        # in 0.3 s slung it out of the soft blades (3 of 8 rack failures, lost in "align")
        pl.add("align", T, fn)
        if self._aim is not None:
            am = self._aim
            z_rel = z_place + PLACE_UP + stack_up  # bottom height at the release
            z_hov = max(z_rel, am["rim"] + TRIM_HOVER)
            am["R"], am["dz"], am["above"] = R, float(z_hov - z_rel), bool(z_rel > am["rim"] - 0.003)
            tip_h = tip_l + np.array([0.0, 0.0, am["dz"]])
            T, fn, xh = P.cart_seg(self.kin, xa, tip_c, tip_h, R, P.GRIP_CLOSED, t_min=0.4)
            pl.add("lower", T, fn)
            self._stack_tail(pl, xh, tip_h, t)
            self.stage = "place"
            return
        T, fn, xl = P.cart_seg(self.kin, xa, tip_c, tip_l, R, P.GRIP_CLOSED,
                               t_min=max(0.4, LOWER_T_RACK) if to_rack else 0.4)  # rack: ease the tilted cup into the funnel
        pl.add("lower", T, fn)
        # user 11/23: opening fully next to the basket swung the outer blade into the basket wall and pushed it -
        # open only to REL_OPEN (the blades let go of the wall), back off and lift, and open fully once clear
        pl.add("open", OPEN_T, lambda s, xl=xl: np.r_[xl, P.GRIP_CLOSED + (REL_OPEN - P.GRIP_CLOSED) * P.quintic(s)])
        # free the fixed jaw (inside the wall) toward the vessel axis before going up, so it cannot hook the rim
        inward = np.r_[axis - tip_l[:2], 0.0]
        inward = inward / max(np.linalg.norm(inward), 1e-6) * 0.010
        T, fn, xf = P.cart_seg(self.kin, xl, tip_l, tip_l + inward, R, REL_OPEN, n=4, t_min=0.3)
        pl.add("free", T, fn)
        if to_rack:  # let the cup slide down the bore
            pl.add("drop", 0.5, lambda s, xf=xf: np.r_[xf, REL_OPEN])
        self.rel = dict(i=i, z=z_place + (0.0 if not to_rack else 1.0), tip=tip_l + inward, R=R, axis=axis, tries=0)
        T, fn, xu = P.cart_seg(self.kin, xf, tip_l + inward, tip_l + inward + np.array([0, 0, 0.06]), R, REL_OPEN)
        pl.add("up", T, fn)
        if REL_OPEN < P.GRIP_OPEN:  # clear of the basket / rack now: open fully for the next grasp
            pl.add("open2", 0.3, lambda s, xu=xu: np.r_[xu, REL_OPEN + (P.GRIP_OPEN - REL_OPEN) * P.quintic(s)])
        self.plan, self.t0, self.stage = pl, t, "place"

    def _stack_tail(self, pl, xh, tip_h, t):
        """nvcomp 11/30: hover (servo + trigger in _apply) -> plunge -> open -> free -> up of a closed-loop stack placement."""
        am = self._aim
        R, axis = am["R"], am["axis"]
        tip_h = np.array(tip_h, float)
        tip_l = tip_h - np.array([0.0, 0.0, am["dz"]])
        pl.add("settle", TRIM_HOLD, lambda s, xh=xh: np.r_[xh, P.GRIP_CLOSED])
        T, fn, xl = P.cart_seg(self.kin, xh, tip_h, tip_l, R, P.GRIP_CLOSED, n=4, t_min=TRIM_LOWER_T)
        pl.add("lower", T, fn)
        pl.add("open", OPEN_T, lambda s, xl=xl: np.r_[xl, P.GRIP_CLOSED + (REL_OPEN - P.GRIP_CLOSED) * P.quintic(s)])
        inward = np.r_[axis - tip_l[:2], 0.0]
        inward = inward / max(np.linalg.norm(inward), 1e-6) * 0.010
        T, fn, xf = P.cart_seg(self.kin, xl, tip_l, tip_l + inward, R, REL_OPEN, n=4, t_min=0.3)
        pl.add("free", T, fn)
        self.rel = dict(i=am["i"], z=am["z_place"], tip=tip_l + inward, R=R, axis=axis, tries=0)
        T, fn, xu = P.cart_seg(self.kin, xf, tip_l + inward, tip_l + inward + np.array([0, 0, 0.06]), R, REL_OPEN)
        pl.add("up", T, fn)
        if REL_OPEN < P.GRIP_OPEN:
            pl.add("open2", 0.3, lambda s, xu=xu: np.r_[xu, REL_OPEN + (P.GRIP_OPEN - REL_OPEN) * P.quintic(s)])
        am.update(xh=np.array(xh, float), xl=np.array(xl, float), tip_h=tip_h, cp=None, th=0.0, trig=False, ochk=False, rel=False, e0=None, to=0.0)
        self.plan, self.t0 = pl, t

    def _trim_back(self, t):
        """The bottom is not in the mouth: back up to the hover (the correction keeps running) and trigger again."""
        am = self._aim
        tip0 = am["tip_h"] - np.array([0.0, 0.0, am["dz"]])
        pl = P.Plan()
        T, fn, xh = P.cart_seg(self.kin, am["xl"], tip0, am["tip_h"], am["R"], P.GRIP_CLOSED, n=4, t_min=0.3)
        pl.add("align", T, fn)
        self._stack_tail(pl, xh, am["tip_h"], t)

    def _plan_unhook(self, t):
        """The released vessel came up with the jaws: back down to the release height, 1 cm further toward its axis,
        then up again (exact state: we see it hanging)."""
        r = self.rel
        r["tries"] += 1
        x_now = self.ep.arm_x(self.s)
        tip_now, _ = self.kin.fk(x_now)
        inward = np.r_[r["axis"] - r["tip"][:2], 0.0]
        inward = inward / max(np.linalg.norm(inward), 1e-6) * 0.010
        down = r["tip"] + inward
        pl = P.Plan()
        T, fn, xd = P.cart_seg(self.kin, x_now, tip_now, down, r["R"], P.GRIP_OPEN, n=6)
        pl.add("unhook", T, fn)
        pl.add("settle", 0.3, lambda s, xd=xd: np.r_[xd, P.GRIP_OPEN])
        T, fn, _ = P.cart_seg(self.kin, xd, down, down + np.array([0, 0, 0.06]), r["R"], P.GRIP_OPEN)
        pl.add("up", T, fn)
        r["tip"] = down
        self.plan, self.t0 = pl, t

    def _plan_nudge(self, t, i):
        """Wedged rack cup (user 11/23: "用整個爪子伸進杯子裡面往上一點點把它勾進去"): the CLOSED gripper (release
        orientation) goes down into the cup's opening along the cup axis (HOOK_DEPTH deep), hooks it from the inside -
        moves over the bore axis while lifting HOOK_LIFT, which pulls the cup off the funnel edge and upright over the
        bore - then pulls straight up, the cup slides off the blades and down the bore. Waits 0.8 s; the place stage
        then judges again (at most NUDGE_MAX hooks per cup)."""
        self.nudges += 1
        ep, r = self.ep, self.rel
        c, q = ep.vessel(i)
        Rv = np.zeros(9)
        mujoco.mju_quat2Mat(Rv, q)
        a = Rv.reshape(3, 3)[:, 2]  # cup axis (bottom -> opening)
        g = S.GEO[0]
        top = c + a * g["h"]  # centre of the opening
        bore = np.array(S.RACK_XY)
        x_now = ep.arm_x(self.s)
        tip_now, _ = self.kin.fk(x_now)
        R = r["R"]
        p_above = top + a * 0.02 + np.array([0, 0, 0.04])
        p_in = top - a * HOOK_DEPTH  # inside the cup
        p_hook = np.r_[bore, p_in[2] + HOOK_LIFT]  # drag the opening over the bore axis, a little up
        p_out = p_hook + np.array([0, 0, 0.08])
        pl = P.Plan()
        for name, (pa, pb), n_, tm in (("hook_pre", (tip_now, p_above), 6, 0.4), ("hook_in", (p_above, p_in), 5, 0.5),
                                       ("hook", (p_in, p_hook), 5, 0.6), ("hook_out", (p_hook, p_out), 5, 0.5)):
            T, fn, x_now = P.cart_seg(self.kin, x_now, pa, pb, R, P.GRIP_CLOSED, n=n_, t_min=tm)
            pl.add(name, T, fn)
        pl.add("hook_wait", 0.8, lambda s, xw=x_now: np.r_[xw, P.GRIP_CLOSED])
        self.nudge_log.append({"t": round(t, 2), "z": round(float(c[2]), 3), "tilt": round(float(tilt_of(q)), 2),
                               "rack_d": round(float(np.linalg.norm(c[:2] - bore)), 3)})
        self.plan, self.t0 = pl, t

    def _plan_open_up(self, t):
        x_now = self.ep.arm_x(self.s)
        tip, R = self.kin.fk(x_now)
        pl = P.Plan()
        pl.add("open", 0.3, lambda s, x=x_now: np.r_[x, P.GRIP_OPEN])
        T, fn, _ = P.cart_seg(self.kin, x_now, tip, tip + np.array([0, 0, 0.05]), R, P.GRIP_OPEN, n=6)
        pl.add("up", T, fn)
        self.plan, self.t0 = pl, t
        if self.ep.row_owner == self.s:
            self.ep.row_owner = None

    def _plan_prep(self, t):
        i, _ = self.tasks[self.k]
        c, _ = self.ep.vessel(i)
        q = self._x_pref(c[:2])
        x_now = self.ep.arm_x(self.s)
        mid = 0.5 * (self.ep.pan[0][0] + self.ep.pan[1][0])
        best = None
        for pan in np.linspace(-0.9, 0.9, 19):  # face the vessel, arm raised (HOME with lift / elbow eased up)
            x = np.r_[pan, HOME[1] + PREP_LIFT, HOME[2], HOME[3], HOME[4], q]
            tip = self.kin.fk(x)[0]
            if (tip[0] > mid - TOKEN_MARGIN) if self.s == "L" else (tip[0] < mid + TOKEN_MARGIN):
                continue  # stay clear of the shared area
            base = np.array(self.ep.pan_xy(self.s)) + np.array([0, (q - x_now[5]) * (1 if self.s == "L" else -1)])
            d_t, d_c = tip[:2] - base, c[:2] - base
            ang = math.acos(np.clip(d_t @ d_c / (np.linalg.norm(d_t) * np.linalg.norm(d_c) + 1e-9), -1, 1))
            if best is None or ang < best[0]:
                best = (ang, x)
        self.prepped = self.k
        if best is None:
            self._plan_hold(t)
            return
        pl = P.Plan()
        T, fn = P.joint_seg(np.r_[x_now, P.GRIP_OPEN], np.r_[best[1], P.GRIP_OPEN])
        pl.add("prep", T, fn)
        self.plan, self.t0 = pl, t

    def _plan_hold(self, t):
        x_now = self.ep.arm_x(self.s)
        pl = P.Plan()
        pl.add("hold", 0.2, lambda s, x=np.r_[self.q_cmd, x_now[5], P.GRIP_OPEN]: x)
        self.plan, self.t0 = pl, t

    def _plan_park(self, t):
        x_now = self.ep.arm_x(self.s)
        pl = P.Plan()
        T, fn = P.joint_seg(np.r_[x_now, P.GRIP_OPEN], np.r_[HOME, 0.0, P.GRIP_OPEN])
        pl.add("park", T, fn)
        self.plan, self.t0, self.stage = pl, t, "park"


_MODEL = {}

if os.environ.get("MJ_COORD", "0") == "1":  # nvcomp 11/25: space-time coordinator (sim/mj/coord.py)
    import sys as _sys

    from . import coord as _coord

    _coord.install(_sys.modules[__name__])


def _one(job):
    """One episode in a worker: its own model (cached per process), RNG seeded from (seed, episode)."""
    e, seed, rack, video_fail, want_video, out, rec_dir = job
    if rack not in _MODEL:
        _, m = S.build(rack=rack)
        _MODEL[rack] = (m, S.Ids(m))
    m, ids = _MODEL[rack]
    rng = np.random.default_rng([seed, e])
    for _ in range(20):  # a layout that cannot hold the commanded vessels: draw again
        try:
            ep = Episode(m, ids, rng, rack=rack, video_all=not video_fail)
            break
        except RuntimeError:
            continue
    rec = os.path.join(rec_dir, f"mj_{'rack' if rack else 'basket'}_s{seed}_e{e:05d}.npz") if rec_dir else None
    r = ep.run(video=os.path.join(out, f"ep{e:03d}.mp4") if want_video else None, record=rec)
    return json.loads(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rack", action="store_true")
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--video-fail", action="store_true", help="record every episode, keep the failed ones")
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--only", default="", help="comma list of episode indices to run (e.g. re-run failures)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--record", default="", help="dir: save successful episodes (30 Hz states) for the Isaac replay")
    a = ap.parse_args()
    out = os.path.join(S.ROOT, "runs", "mj", a.tag)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.record:
        os.makedirs(a.record, exist_ok=True)
    jobs = [(e, a.seed, a.rack, a.video_fail, e < a.video or a.video_fail, out, a.record) for e in range(a.episodes)]
    if a.only:
        keep = {int(v) for v in a.only.split(",")}
        jobs = [j for j in jobs if j[0] in keep]
    if a.workers > 1:
        import multiprocessing as mp  # noqa: PLC0415

        with mp.get_context("spawn").Pool(a.workers) as pool:
            rows = pool.map(_one, jobs, chunksize=1)
    else:
        rows = [_one(j) for j in jobs]
    for e, r in enumerate(rows):
        arm_ok = {s: (int(sum(v["ok"])), len(v["ok"])) for s, v in r["arms"].items()}
        if not r["ok"] or a.workers == 1:
            print(f"ep {e:3d} ok={int(r['ok'])} t={r['t']:5.1f}s arms={arm_ok} fails={ {s: v['fail'] for s, v in r['arms'].items()} }",
                  flush=True)
    n = len(rows)
    per = {s: [sum(v["ok"]) for r in rows for v in [r["arms"][s]]] for s in S.SIDES}
    tot = {s: sum(len(r["arms"][s]["ok"]) for r in rows) for s in S.SIDES}
    summ = {"episodes": n, "joint": sum(r["ok"] for r in rows) / n,
            "per_arm_task": {s: (sum(per[s]) / tot[s] if tot[s] else None) for s in S.SIDES},
            "wall_s": round(time.time() - t0, 1), "rack": a.rack, "seed": a.seed}
    fails = {}
    for r in rows:
        for v in r["arms"].values():
            for f in v["fail"]:
                fails[f] = fails.get(f, 0) + 1
    summ["fails"] = fails
    json.dump({"summary": summ, "episodes": rows}, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print("SUMMARY", json.dumps(summ))


# --- nvcomp release tracer (11/30): MJ_RELTRACE=<dir> logs every control step of the place stage (+2 s after it):
# held vessel pose, the same-basket partner vessel, measured tip, jaw command / measured jaw. No behaviour change.
_RT_DIR = os.environ.get("MJ_RELTRACE", "")
if _RT_DIR:
    os.makedirs(_RT_DIR, exist_ok=True)
    _RT_F = open(os.path.join(_RT_DIR, f"rt_{os.getpid()}.jsonl"), "a", buffering=1)
    _rt_step0 = ArmRunner.step

    def _rt_step(self, t):
        _rt_step0(self, t)
        try:
            ep = self.ep
            if self.stage == "place" and self.k < len(self.tasks):
                self._rt_task, self._rt_until = self.tasks[self.k], t + 2.0
            tk = getattr(self, "_rt_task", None)
            if tk is None or t > getattr(self, "_rt_until", -1.0):
                return
            i, j = tk
            c, q = ep.vessel(i)
            x = ep.arm_x(self.s)
            tip, _ = self.kin.fk(x)
            nm = self.plan.at(t - self.t0)[0] if self.plan is not None else "-"
            row = {"ep": int(getattr(ep, "idx", -1)), "s": self.s, "t": round(float(t), 3), "st": self.stage, "nm": nm, "obj": int(i), "b": int(j),
                   "c": [round(float(v), 4) for v in c], "tilt": round(float(tilt_of(q)), 3), "tip": [round(float(v), 4) for v in tip],
                   "gc": round(float(getattr(self, "grip_cmd", float("nan"))), 3), "tries": int(self.rel["tries"]) if getattr(self, "rel", None) else -1,
                   "relz": round(float(self.rel["z"]), 4) if getattr(self, "rel", None) else None,
                   "ax": [round(float(v), 4) for v in self.rel["axis"]] if getattr(self, "rel", None) else None}
            tr_ = getattr(self, "_trim", None)
            if tr_ is not None and tr_["k"] == self.k:
                row["trn"], row["tre"], row["tro"] = int(tr_["n"]), list(tr_["e"]), list(tr_.get("o", []))
            sc = getattr(ep, "script", None)
            if sc is not None:
                row["g"] = round(float(sc.snap["grip"][self.s][ep.row]), 3)
            oth = []
            for o, jb in ep.pairs:
                if o != i:
                    co, qo = ep.vessel(o)
                    oth.append([int(o), int(jb)] + [round(float(v), 4) for v in co] + [round(float(tilt_of(qo)), 3)])
            row["oth"] = oth
            _RT_F.write(json.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _RT_F.write(json.dumps({"err": repr(e_)}) + "\n")

    ArmRunner.step = _rt_step


# --- nvcomp pick tracer (12/3): MJ_PICKTRACE=<dir> logs every control step of the pick stage (+1 s after it).
_PT_DIR = os.environ.get("MJ_PICKTRACE", "")
if _PT_DIR:
    os.makedirs(_PT_DIR, exist_ok=True)
    _PT_F = open(os.path.join(_PT_DIR, f"pk_{os.getpid()}.jsonl"), "a", buffering=1)
    _pt_step0 = ArmRunner.step

    def _pt_step(self, t):
        st0 = self.stage
        _pt_step0(self, t)
        try:
            ep = self.ep
            if (st0 == "pick" or self.stage == "pick") and self.k < len(self.tasks):
                self._pt_task, self._pt_until = self.tasks[self.k], t + 1.0
            tk = getattr(self, "_pt_task", None)
            if tk is None or t > getattr(self, "_pt_until", -1.0):
                return
            i, j = tk
            c, q = ep.vessel(i)
            x = ep.arm_x(self.s)
            tip, R_ = self.kin.fk(x)
            Rv = np.zeros(9)
            mujoco.mju_quat2Mat(Rv, q)
            Rv = Rv.reshape(3, 3)
            nm = self.plan.at(t - self.t0)[0] if self.plan is not None else "-"
            row = {"ep": int(getattr(ep, "idx", -1)), "s": self.s, "t": round(float(t), 3), "st": self.stage, "st0": st0, "nm": nm, "obj": int(i),
                   "c": [round(float(v), 4) for v in c], "tilt": round(float(tilt_of(q)), 3), "tip": [round(float(v), 4) for v in tip],
                   "pgv": [round(float(v), 4) for v in R_.T @ (c - tip)], "vz_g": [round(float(v), 3) for v in R_.T @ Rv[:, 2]],
                   "gc": round(float(getattr(self, "grip_cmd", float("nan"))), 3), "retries": int(self.retries),
                   "qe": round(float(np.abs(x[:5] - self.q_cmd).max()), 4), "zp": round(float(getattr(self, "z_pick", 0.0)), 4)}
            tg = getattr(self, "tip_grasp", None)
            if tg is not None:
                row["tg"] = [round(float(v), 4) for v in tg]
                Rg = getattr(self, "R_grasp", None)
                if Rg is not None:
                    row["re"] = round(float(np.linalg.norm(P.rot_err(R_, Rg))), 4)
                    row["tg_g"] = [round(float(v), 4) for v in Rg.T @ (tip - tg)]  # measured tip - planned tip, in the planned gripper frame
            sc = getattr(ep, "script", None)
            if sc is not None:
                row["g"] = round(float(sc.snap["grip"][self.s][ep.row]), 3)
            _PT_F.write(json.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _PT_F.write(json.dumps({"err": repr(e_)}) + "\n")

    ArmRunner.step = _pt_step


if __name__ == "__main__":
    main()
