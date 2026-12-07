"""Cup / bowl sorting into open baskets with nesting, BOTH ARMS AT ONCE (BiTidy-CupBasket-SO101).

Scene (facing layout, as LidSort): left arm base (-0.05, 0) facing +x, right arm base (0.39, 0) facing -x. Three open
kinematic baskets A/B/C (``IN_L`` x ``IN_W`` inside, default 16 x 11 cm, 3 cm walls, thin floor) stand in a row along
y at x ~ ``ROW_X``, long axis along x: the CUP zone is the -x half, the BOWL zone the +x half. Six vessels start on the
table beside the row: objects 0-2 cups (red, green, blue), 3-5 bowls (red, green, blue).

Vessels are compound rigid bodies (``_spawn_vessel``): a ring of ``nseg`` tilted box wall segments + two crossed square
floor plates; same-type vessels nest physically. Nominal nesting step = wall / sin(taper): cups ~20 mm, bowls ~5.6 mm.

COMMAND = one instruction with up to two (object, basket) pairs, e.g. "紅碗放B，綠杯放A". The env assigns each pair to
an arm (nearest arm; if both objects are nearest the same arm, the 2 x 2 assignment with the smaller total distance), so
the command is stored per ARM SLOT: ``cmd[:, s] = (object, basket, active)``, slot 0 = left arm, slot 1 = right arm.
A single instruction leaves one slot inactive (``P_SINGLE``). ``BITIDY_CB_CMD=k0,j0,k1,j1`` fixes the pairs (k1 = -1:
single). Both arms work at the same time.

Success (joint): every active slot's vessel rests upright in its basket's zone of its type (nested on that zone's
stack if it holds same-type vessels: xy within ``NEST_XY`` of the stack axis, z in the nesting window, tilt <
``TILT_MAX``), no other vessel moved more than ``OTHER_TOL`` (the joined stacks excepted), all jaws clear of the
commanded vessels, for ``STABLE_STEPS``. Per-arm success is also latched (stats).

Chaining: ``_state(env)`` keeps per-object ``loc`` (basket or -1 = table) and ``level`` at reset; "partly done" starts
(``PRESORT``) put non-commanded vessels in baskets (stacked) so each commanded zone holds 0, 1 or 2 same-type vessels.

Randomization (``BITIDY_CB_DISP`` none / medium / wide, default wide; LidSort's wide scheme): basket order shuffled,
row shift / yaw, gaps widened, each basket offset / turned, arm bases displaced (offsets in the obs), random vessel
starts in the arms' reach bands (each commanded vessel in the band of the arm it is meant for), pose noise on the policy
obs. ``BITIDY_CB_OBJ=fixed``: the ``FIXED_SLOTS`` (no row / base randomization with ``BITIDY_CB_DISP=none``).
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, RewardTermCfg, TerminationTermCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.utils import clone
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_mul

from isaaclab_tutorial.tasks.place_vial import mdp
from isaaclab_tutorial.tasks.place_vial.config.so101.env_cfg import _bind_workshop_contact_material

from . import env_cfg as base
from . import servo
from .env_cfg import TABLE_TOP, pad_center

_JOINTS, _ARM_JOINTS = list(base.JOINTS), list(base.ARM_JOINTS)


def _f(name: str, default) -> float:
    return float(os.environ.get(name, default))


def _pair(name: str, default: str) -> tuple[float, float]:
    a, b = (float(v) for v in os.environ.get(name, default).split(","))
    return a, b


# ---------------------------------------------------------------- objects

N_OBJ, N_BASKET, N_SLOT = 6, 3, 2
CUP, BOWL = 0, 1
OBJ_TYPE = (CUP, CUP, CUP, BOWL, BOWL, BOWL)
OBJ_NAMES = ("red cup", "green cup", "blue cup", "red bowl", "green bowl", "blue bowl")
OBJ_COLORS = ((0.9, 0.12, 0.12), (0.1, 0.7, 0.2), (0.12, 0.3, 0.95)) * 2
"""Colour + type name an object: "紅杯" = 0, "綠杯" = 1, "藍杯" = 2, "紅碗" = 3, "綠碗" = 4, "藍碗" = 5."""
BASKET_NAMES = ("A", "B", "C")
BASKET_COLORS = ((0.86, 0.86, 0.82), (0.66, 0.5, 0.32), (0.32, 0.34, 0.38))
"""A light grey, B wood, C dark grey."""
PALETTE = os.environ.get("BITIDY_CB_PALETTE", "orig")
"""``orig``: the colours above (g2 and earlier). ``paint`` (user 11/19): the user's spray paints, sRGB sampled from the
shop photo: vessels 大紅 5# / 美術黃 41# / 天藍 15# (cup + bowl of each), baskets A 白 / B 紫羅蘭 549# / C 銀灰 125#;
gripper jaws and table cloth black (wx_env). The nominal diffuse is s ** 1.6 (between sRGB s and linear s ** 2.2); with
WX_REAL VIS each vessel / basket colour is redrawn per episode, per channel in [s ** 2.2, s] (paint, lighting and camera
response are not calibrated)."""
PAINT_SRGB = {"red": (0.89, 0.231, 0.18), "yellow": (0.961, 0.859, 0.341), "skyblue": (0.373, 0.643, 0.796),
              "white": (0.92, 0.92, 0.92), "violet": (0.392, 0.239, 0.596), "silver": (0.702, 0.722, 0.737),
              # 11/20: three more (玉綠 / 淺水綠 302 / 福田藍 382)
              "jade": (0.663, 0.808, 0.49), "aqua": (0.635, 0.851, 0.788), "royal": (0.227, 0.325, 0.62),
              # 11/20 day: pink (no shop number yet; a typical pink spray paint)
              "pink": (0.937, 0.584, 0.698)}
PAINT_NAMES = ("red", "yellow", "skyblue", "jade", "aqua", "royal", "white", "violet", "silver")
PAINT9_OBJ = ("red", "yellow", "skyblue", "pink", "aqua", "royal")
PAINT9_BASKET = ("white", "violet", "jade")
"""``paint9`` (user 11/20 day): fixed colours, every object its own, picked by CIELAB distance from the ten paints:
silver dropped (white / silver differ in lightness only, dE 19, chroma distance 3); the two closest remaining pairs
(violet / royal dE 22, white / aqua dE 24) are split between a basket and a bowl, which differ in shape too. Cups keep
red / yellow / sky blue and baskets A white / B violet (as ``paint``); bowls pink / aqua / royal, basket C jade."""
# --- nvcomp realpal (12/6): the real cell's colours by env; unset = unchanged
if os.environ.get("BITIDY_CB_PAINT_SRGB"):
    for _kv in os.environ["BITIDY_CB_PAINT_SRGB"].split(","):
        _k, _v = _kv.split(":")
        PAINT_SRGB[_k] = tuple(float(_x) for _x in _v.split("/"))
        assert len(PAINT_SRGB[_k]) == 3, _kv
if os.environ.get("BITIDY_CB_PAINT9_OBJ"):
    PAINT9_OBJ = tuple(os.environ["BITIDY_CB_PAINT9_OBJ"].split(","))
    assert len(PAINT9_OBJ) == 6 and all(_k in PAINT_SRGB for _k in PAINT9_OBJ), PAINT9_OBJ
if os.environ.get("BITIDY_CB_PAINT9_BASKET"):
    PAINT9_BASKET = tuple(os.environ["BITIDY_CB_PAINT9_BASKET"].split(","))
    assert len(PAINT9_BASKET) == 3 and all(_k in PAINT_SRGB for _k in PAINT9_BASKET), PAINT9_BASKET
if PALETTE == "paint9":
    OBJ_NAMES = ("red cup", "yellow cup", "blue cup", "pink bowl", "aqua bowl", "royal bowl")
    if os.environ.get("BITIDY_CB_PAINT9_OBJ"):
        OBJ_NAMES = tuple(f"{_p} {'cup' if _i < 3 else 'bowl'}" for _i, _p in enumerate(PAINT9_OBJ))
    OBJ_SRGB = tuple(PAINT_SRGB[k] for k in PAINT9_OBJ)
    BASKET_SRGB = tuple(PAINT_SRGB[k] for k in PAINT9_BASKET)
    OBJ_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in OBJ_SRGB)
    BASKET_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in BASKET_SRGB)
elif PALETTE == "paint":
    OBJ_NAMES = ("red cup", "yellow cup", "blue cup", "red bowl", "yellow bowl", "blue bowl")
    OBJ_SRGB = tuple(PAINT_SRGB[k] for k in ("red", "yellow", "skyblue")) * 2
    BASKET_SRGB = tuple(PAINT_SRGB[k] for k in ("white", "violet", "silver"))
    OBJ_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in OBJ_SRGB)
    BASKET_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in BASKET_SRGB)
elif PALETTE == "random":  # user 11/20: every object its own random colour per episode (wx_env.palette_reset)
    OBJ_NAMES = ("cup 0", "cup 1", "cup 2", "bowl 3", "bowl 4", "bowl 5")
    OBJ_SRGB = tuple(PAINT_SRGB[k] for k in PAINT_NAMES[:6])
    BASKET_SRGB = tuple(PAINT_SRGB[k] for k in ("white", "violet", "silver"))
    OBJ_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in OBJ_SRGB)
    BASKET_COLORS = tuple(tuple(round(c ** 1.6, 4) for c in s) for s in BASKET_SRGB)
elif PALETTE != "orig":
    raise ValueError(f"BITIDY_CB_PALETTE={PALETTE!r}: orig | paint | paint9 | random")
PAINT_MAT = PALETTE in ("paint", "paint9", "random")
"""Vessels / baskets get a runtime-writable PreviewSurface (``<prim>/Looks/paint``) instead of a display colour only."""
ARMS =("robot_left", "robot_right")


def _geo(prefix: str, r_top, r_bot, h, t, floor, mass, nseg) -> dict:
    g = {"r_top": _f(f"{prefix}_RTOP", r_top), "r_bot": _f(f"{prefix}_RBOT", r_bot), "h": _f(f"{prefix}_H", h),
         "t": _f(f"{prefix}_T", t), "floor": _f(f"{prefix}_FLOOR", floor), "mass": _f(f"{prefix}_MASS", mass),
         "nseg": int(_f(f"{prefix}_NSEG", nseg))}
    g["alpha"] = math.atan2(g["r_top"] - g["r_bot"], g["h"])  # wall taper from vertical
    g["z0"] = 0.5 * g["t"] * math.sin(g["alpha"]) + 0.0005  # wall bottoms just above the plate bottom
    g["rim"] = g["z0"] + g["h"]  # rim height above the object origin (bottom centre)
    g["pitch"] = g["t"] / math.sin(g["alpha"])  # nesting step, faces aligned
    g["pitch_max"] = g["pitch"] + g["r_top"] * (1.0 / math.cos(math.pi / g["nseg"]) - 1.0) / math.tan(g["alpha"])
    g["r_in"] = g["r_top"] - g["t"] / math.cos(g["alpha"])  # inner rim radius (apothem)
    return g


CUP_GEO = _geo("BITIDY_CB_CUP", 0.025, 0.018, 0.055, 0.0025, 0.003, 0.008, 16)
"""Cup: 50 mm top OD, 36 mm bottom OD, 55 mm tall, 2.5 mm walls (taper ~7.3 deg, nesting step ~20 mm), 8 g."""
BOWL_GEO = _geo("BITIDY_CB_BOWL", 0.040, 0.0225, 0.035, 0.0025, 0.003, 0.010, 16)
"""Bowl: 80 mm top OD, 45 mm bottom OD, 35 mm tall, 2.5 mm walls (taper ~26.6 deg, nesting step ~5.6 mm), 10 g."""
GEO = (CUP_GEO, BOWL_GEO)

# ---------------------------------------------------------------- baskets / layout

BASE_SEP = _f("BITIDY_CB_BASE_SEP", 0.44)
"""Distance between the two arm bases along x (default 0.44: left (-0.05, 0), right (0.39, 0))."""
BASE_MID = _f("BITIDY_CB_BASE_MID", 0.17)
FACING_X = _f("BITIDY_CB_FACING_X", round(BASE_MID + BASE_SEP / 2, 6))
"""Right arm base x (faces -x); left arm base x is ``BITIDY_CB_LEFT_X``. Both override BASE_SEP / BASE_MID."""
LEFT_BASE = (_f("BITIDY_CB_LEFT_X", round(BASE_MID - BASE_SEP / 2, 6)), 0.0)
BASE_SEP = FACING_X - LEFT_BASE[0]
# BITIDY_CB_SLIDE with BITIDY_CB_SLIDE_MIRROR=1 (default; user 11/22: the two stages parallel, not staggered): the right
# arm stands on the MIRRORED stage (motor end on the same side as the left one) and moves +SLIDE_ALIGN_DY along y so both
# pan axes and both stages line up (the root is 22.2 mm off the pan axis along the travel).
_SLIDE_ON = os.environ.get("BITIDY_CB_SLIDE", "0") == "1"
SLIDE_MIRROR = _SLIDE_ON and os.environ.get("BITIDY_CB_SLIDE_MIRROR", "1") == "1"
SLIDE_ALIGN_DY = 0.0444 if SLIDE_MIRROR else 0.0  # 2 x 22.2 mm
RIGHT_BASE = (FACING_X, SLIDE_ALIGN_DY)
BASES = (LEFT_BASE, RIGHT_BASE)
_ARM_YAW0 = {"robot_left": math.pi / 2, "robot_right": -math.pi / 2}

IN_L = _f("BITIDY_CB_IN_L", 0.16)  # inside length (basket u axis, along x at yaw 0)
IN_W = _f("BITIDY_CB_IN_W", 0.11)  # inside width (v axis, along the row)
B_WALL = _f("BITIDY_CB_WALL", 0.003)
B_WALL_H = _f("BITIDY_CB_WALL_H", 0.03)
B_FLOOR = _f("BITIDY_CB_FLOOR", 0.003)
WALL_GAP = 0.001  # kinematic basket floats 1 mm over the kinematic desk
FLOOR_Z = TABLE_TOP + WALL_GAP + B_FLOOR
"""Top of the basket floor: a vessel in a basket rests with its origin here."""
B_TOP_Z = TABLE_TOP + B_WALL_H
ZONE_MARGIN = _f("BITIDY_CB_ZONE_MARGIN", 0.008)
ZONE_U = (_f("BITIDY_CB_ZONE_CUP", -IN_L / 2 + CUP_GEO["r_top"] + ZONE_MARGIN),
          _f("BITIDY_CB_ZONE_BOWL", IN_L / 2 - BOWL_GEO["r_top"] - ZONE_MARGIN))
"""Zone centres along the basket's u axis (-x half: cups, toward the left arm; +x half: bowls)."""

ROW_X = _f("BITIDY_CB_ROW_X", 0.16)
ROW_Y = _f("BITIDY_CB_ROW_Y", 0.0)
ROW_GAP = _f("BITIDY_CB_ROW_GAP", 0.008)
ROW_PITCH = IN_W + 2 * B_WALL + ROW_GAP
_DISP = {  # row xy, row yaw, base xy, base yaw, gap extra hi, box off, box yaw
    "none": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "medium": (0.02, 0.08, 0.01, 0.033, 0.01, 0.01, 0.05),
    "wide": (0.03, 0.15, 0.015, 0.05, 0.015, 0.015, 0.10),
}
DISP = os.environ.get("BITIDY_CB_DISP", "wide")
_d = _DISP[DISP]
ROW_JITTER = _pair("BITIDY_CB_ROW_JITTER", f"{_d[0]},{_d[0]}")
ROW_YAW = _f("BITIDY_CB_ROW_YAW", _d[1])
BASE_JITTER = _f("BITIDY_CB_BASE_JITTER", _d[2])
BASE_YAW = _f("BITIDY_CB_BASE_YAW", _d[3])
# wider arm placement (11/21, VLA data): each base moves BACK (away from the other arm, along its own facing axis) by
# U(0, BASE_BACK), SIDEWAYS (along y) by U(-BASE_SIDE, BASE_SIDE) and UP by U(0, BASE_UP) (on a riser), on top of
# the +-BASE_JITTER / +-BASE_YAW jitter. The IK works on the true base pose, so the scripted oracle follows it.
BASE_BACK = _f("BITIDY_CB_BASE_BACK", 0.0)
BASE_SIDE = _f("BITIDY_CB_BASE_SIDE", 0.0)
BASE_UP = _f("BITIDY_CB_BASE_UP", 0.0)
# BITIDY_CB_SLIDE=1 (user 11/22, cad/slide_t8_v10_tag40 -> cad/slide/make_slide_usd.py): each arm stands on the T8 slide
# stage V10 (rear 2020 x 600, HGR15 x 300, T8 x 500, NEMA17; printed parts black, AprilTag plaques white / black). The
# SO-101 base bottom is 104 mm over the desk and the travel runs across the arm's facing direction. Visuals from
# cad/slide/usd/slide_v10.usda: the fixed part (2020, rail, T8, motor, legs, tags) is a kinematic body placed per episode
# where the base stands (BASE_BACK / SIDE / JITTER / YAW now say where the whole stage stands on the desk; BASE_UP is
# ignored); the carriage hangs under the base link and the arm root rides on it: q along the robot x axis (= env +-y),
# |q| <= SLIDE_MAX, moved before every physics step toward st["slide_target"] at <= SLIDE_SPEED (user 11/22: the slide
# follows where everything is). BITIDY_CB_SLIDE_Q = track (default): starts at home +-SLIDE_NOISE, the oracle drives it
# abreast of the vessel while reaching for it and abreast of the destination (basket zone / cup rack) while carrying,
# held still while grasping / placing; mid: one static q per episode (abreast of the middle of vessel and destination);
# a number: that static q. The arm keeps its 6 joints (the slide is not a policy action yet); vla_record logs q per step.
SLIDE = os.environ.get("BITIDY_CB_SLIDE", "0") == "1"
SLIDE_MODE = os.environ.get("BITIDY_CB_SLIDE_Q", "track")
SLIDE_MAX = _f("BITIDY_CB_SLIDE_MAX", 0.112)  # soft limits of the V10 stage
SLIDE_NOISE = _f("BITIDY_CB_SLIDE_NOISE", 0.03)
SLIDE_SPEED = _f("BITIDY_CB_SLIDE_SPEED", 0.10)  # m/s (T8 x 8 at 750 rpm)
SLIDE_Q = 0.0 if SLIDE_MODE in ("track", "mid") else float(SLIDE_MODE)
if abs(SLIDE_Q) > SLIDE_MAX:
    raise ValueError(f"BITIDY_CB_SLIDE_Q={SLIDE_Q} is outside the slide's soft limits (+-{SLIDE_MAX} m)")
SLIDE_DIR = os.environ.get("WX_SLIDE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cad",
                                                        "slide", "usd"))
# BITIDY_CB_SLIDE_JOINT=1 (oracle V4, 11/22; needs BITIDY_CB_SLIDE=1): the carriage is a REAL actuated prismatic joint
# ``slide`` in each arm's articulation (world -fixed- slide_anchor -prismatic x- base), position-driven (kp / kd / force
# below), instead of teleporting the fixed-base root every physics step (Newton / MuJoCo-warp treats that as a mocap
# move with zero velocity, so a held vessel is not carried along by friction). The root pose writes then place the
# stage (anchor); q lives in the joint (``slide_joint_write`` at reset; the oracle sets its position target).
SLIDE_JOINT = SLIDE and os.environ.get("BITIDY_CB_SLIDE_JOINT", "0") == "1"
SLIDE_KP = _f("BITIDY_CB_SLIDE_KP", 3000.0)  # N/m (MuJoCo replica sim/mj/scene.py)
SLIDE_KD = _f("BITIDY_CB_SLIDE_KD", 150.0)  # N s/m
SLIDE_FMAX = _f("BITIDY_CB_SLIDE_FMAX", 60.0)  # N
SLIDE_DESK_Z_ROBOT = -0.07392  # the desk under the stage in the robot (base link) frame (cad/slide/usd/slide_v10_layout.json)
SLIDE_DZ = TABLE_TOP - SLIDE_DESK_Z_ROBOT  # robot root height on the stage (base bottom 0.03008 -> 104 mm over the desk)
# Keep-out for vessel starts: the stage's fixed parts within 75 mm of the desk, as stage rectangles (x0, x1, y0, y1) in mm
# (x travel, +y arm reach): the rear band (2020, rail, T8, motor, KP08s, stops, back legs, tag plaques) and the two front
# legs. In the stage body frame (= the robot frame at q = 0) x_r = 22.2 - x_s, y_r = 32.625 - y_s (mm); the arm reaches
# along -y_r.
# Between the two end blocks only the 2020 / rail (y_s <= 10) reach the desk zone: the carriage bottom is 78 mm and the
# T8 68 mm over the desk (a 56 mm cup fits under), so y_s 12..85 stays open there (next to the arm base).
_SLIDE_KEEP_STAGE = ((-400.0, 320.0, -125.0, 12.0),  # 2020, rail, back legs, tag plaques (y_s +-44 at the ends)
                     (-400.0, -177.0, -125.0, 85.0), (193.0, 320.0, -125.0, 85.0),  # motor / KP08 drive / KP08 end blocks
                     (-339.0, -275.0, 85.0, 135.0), (195.0, 259.0, 85.0, 135.0))  # front legs
SLIDE_KEEP = tuple(((22.2 - x1) / 1000, (22.2 - x0) / 1000, (32.625 - y1) / 1000, (32.625 - y0) / 1000)
                   for x0, x1, y0, y1 in _SLIDE_KEEP_STAGE)
"""Stage keep-out rectangles (x0, x1, y0, y1) in the stage body frame (robot frame at q = 0), m."""
SLIDE_KEEP_M = tuple((0.0444 - x1, 0.0444 - x0, y0, y1) for x0, x1, y0, y1 in SLIDE_KEEP)  # mirrored stage
SLIDE_KEEP_ARM = (SLIDE_KEEP, SLIDE_KEEP_M if SLIDE_MIRROR else SLIDE_KEEP)  # per arm (left, right)
GAP_EXTRA = _pair("BITIDY_CB_GAP_EXTRA", f"0,{_d[4]}")
BOX_OFF = _f("BITIDY_CB_BOX_OFF", _d[5])
BOX_YAW = _f("BITIDY_CB_BOX_YAW", _d[6])
OBS_NOISE = _f("BITIDY_CB_OBS_NOISE", 0.004 if DISP != "none" else 0.0)
OBS_YAW_NOISE = _f("BITIDY_CB_OBS_YAW_NOISE", 0.05 if DISP != "none" else 0.0)

OBJ_MODE = os.environ.get("BITIDY_CB_OBJ", "fixed" if DISP == "none" else "random")
OBJ_X = _pair("BITIDY_CB_OBJ_X", f"{round(LEFT_BASE[0] - 0.03, 6)},{round(FACING_X + 0.03, 6)}")  # default -0.08,0.42
OBJ_Y = _pair("BITIDY_CB_OBJ_Y", "0.12,0.34")  # |y| range (both sides of the row)
OBJ_BAND = _pair("BITIDY_CB_OBJ_BAND", "0.16,0.27")
"""A start must lie this far (m) from the nominal base of the arm meant to pick it (any arm for the others)."""
OBJ_SEP = _f("BITIDY_CB_OBJ_SEP", 0.015)  # extra gap between vessel rims
OBJ_BASKET_CLR = _f("BITIDY_CB_OBJ_BASKET_CLR", 0.015)  # gap between a vessel rim and a basket's outer wall

# BITIDY_CB_RACK=1 (user 11/22, cad/cup_rack): cups no longer go into a basket but are dropped into the funnel of the
# self-stacking cup rack (a C-shaped tube: 53 mm bore, front opening up to 104 mm, throat 104-114, funnel 53 -> 96 mm up
# to 144 mm, base plate 110 x 100 x 4), grey, standing behind the basket row (top-camera view). The oracle lets go with
# the cup bottom at RACK_REL above the table; a cup slot is done when the cup sits upright in the bore on the floor or
# on the cups already in the rack (non-commanded cups may start stacked in it, loc = RACK_LOC). At most one cup per
# instruction. Objects never start on / behind the rack (camera shadow).
RACK = os.environ.get("BITIDY_CB_RACK", "0") == "1"
RACK_XY = _pair("BITIDY_CB_RACK_XY", "0.17,0.26")
RACK_YAW = _f("BITIDY_CB_RACK_YAW", math.pi / 2)  # direction of the front opening (rack local +x) in the env frame
RACK_COLOR = tuple(float(v) for v in os.environ.get("BITIDY_CB_RACK_COLOR", "0.55,0.55,0.55").split(","))
RACK_BORE_R, RACK_WALL = 0.0265, 0.004
RACK_FLOOR_Z = TABLE_TOP + 0.004  # cup bottom seat (the 2 mm recess is not modelled)
RACK_TOP_Z = TABLE_TOP + 0.144
RACK_REL_Z = TABLE_TOP + _f("BITIDY_CB_RACK_REL", 0.135)  # cup bottom height where the oracle lets go
RACK_XY_TOL = _f("BITIDY_CB_RACK_XY_TOL", 0.012)
# TPU side sleeve S02 (user 11/22, F:\SO101_CAD_designs\cup_rack_tpu_sleeve_v02): one-piece C sleeve (inner 61.4, outer
# 67.8, wraps 240 deg centred on the front opening, rear 120 deg open, z 4..104) snapped over the rack's tube so the
# dropped cups cannot bounce out of the front opening. Always on for data collection (BITIDY_CB_RACK_SLEEVE=0: without).
RACK_SLEEVE = os.environ.get("BITIDY_CB_RACK_SLEEVE", "1") == "1"
RACK_SLEEVE_COLOR = tuple(float(v) for v in os.environ.get("BITIDY_CB_RACK_SLEEVE_COLOR", "0.05,0.05,0.05").split(","))
RACK_SHADOW = _f("BITIDY_CB_RACK_SHADOW", 0.25)  # no vessel start this far behind the rack (top camera looks along +y)
RACK_LOC = -2
FIXED_SLOTS = ((0.06, 0.235), (0.29, 0.235), (0.06, -0.235), (-0.04, 0.25), (0.38, 0.25), (0.33, -0.25))
"""``BITIDY_CB_OBJ=fixed`` (and the sampling fallback): object k starts at slot k (cups 0/2 + bowl 3 by the left arm,
cup 1 + bowls 4/5 by the right arm)."""
FIXED_ARM = (0, 1, 0, 0, 1, 1)

P_SINGLE = _f("BITIDY_CB_P_SINGLE", 0.15)
"""Share of single-pair instructions (one slot inactive: that arm stays home)."""
PRESORT = _f("BITIDY_CB_PRESORT", 0.6)
DEPTH_P = tuple(float(v) for v in os.environ.get("BITIDY_CB_DEPTH_P", "0.34,0.33,0.33").split(","))
"""Partly done starts: P(each commanded zone already holds 0 / 1 / 2 same-type vessels), as far as vessels allow."""
PRESORT_OTHER = _f("BITIDY_CB_PRESORT_OTHER", 0.4)
STACK_JITTER = _f("BITIDY_CB_STACK_JITTER", 0.002)
FIXED_CMD = os.environ.get("BITIDY_CB_CMD")

# ---------------------------------------------------------------- success

NEST_XY = _f("BITIDY_CB_NEST_XY", 0.01)
ZONE_XY = _f("BITIDY_CB_ZONE_XY", 0.025)
Z_TOL = _f("BITIDY_CB_Z_TOL", 0.006)
TILT_MAX = _f("BITIDY_CB_TILT_MAX", 0.2)
OTHER_TOL = _f("BITIDY_CB_OTHER_TOL", 0.015)
JAW_CLEAR = _f("BITIDY_CB_JAW_CLEAR", 0.012)
LIFT = _f("BITIDY_CB_LIFT", 0.03)
OVER_XY = _f("BITIDY_CB_OVER_XY", 0.015)
SETTLE_STEPS = int(_f("BITIDY_CB_SETTLE", 6))
STABLE_STEPS = 10
EPISODE_S = _f("BITIDY_CB_EPISODE_S", 60)
_STAGES = ("grasp", "lift", "over", "placed", "released")
FLAGS = tuple(f"{a}_{s}" for a in ("L", "R") for s in _STAGES) + ("other_moved",)
"""Per arm slot: grasp, lift, over, placed, released; then other_moved (11)."""
MILESTONE_W = tuple(float(v) for v in os.environ.get("BITIDY_CB_MILESTONE_W", "1,2,3,5,3,-5").split(","))
"""Weights of the 5 per-arm stages (paid once per arm) and of other_moved."""
TILT_PEN = _f("BITIDY_CB_TILT_PEN", 0.0)
"""> 0: one-time penalty (reward -TILT_PEN, once per arm slot and episode) when the slot's vessel rests tipped in a
basket: tilt > ``TILT_PEN_TH`` inside any basket's footprint, below its rim + 7 cm, slower than 5 cm/s, for
``TILT_PEN_STEPS`` steps in a row. 0 (default): no reward term."""
TILT_PEN_TH = _f("BITIDY_CB_TILT_PEN_TH", 0.2)
TILT_PEN_STEPS = int(_f("BITIDY_CB_TILT_PEN_STEPS", 5))
DIAG = bool(os.environ.get("BITIDY_CB_DIAG"))
"""Failure classification of first-episode slots (``BITIDY_CB_DIAG`` JSON line), see :func:`_diag_features`."""

# ---------------------------------------------------------------- state


def _state(env) -> dict:
    env = getattr(env, "unwrapped", env)
    if not hasattr(env, "_cb"):
        n, dev = env.num_envs, env.device
        env._cb = {
            "cmd": torch.zeros((n, N_SLOT, 3), dtype=torch.long, device=dev),  # per arm slot: object, basket, active
            "basket": torch.zeros((n, N_BASKET, 3), device=dev),  # x, y, yaw (env frame)
            "loc": torch.full((n, N_OBJ), -1, dtype=torch.long, device=dev),  # basket at reset (-1: table)
            "level": torch.zeros((n, N_OBJ), dtype=torch.long, device=dev),
            "depth": torch.zeros((n, N_SLOT), dtype=torch.long, device=dev),  # same-type vessels in each slot's zone
            "ref": torch.zeros((n, N_OBJ, 3), device=dev),  # settled start positions
            "base_off": torch.zeros((n, 6), device=dev),
            "base_dz": torch.zeros((n, 2), device=dev),  # BITIDY_CB_BASE_UP lift per arm
            "slide_q": torch.zeros((n, 2), device=dev),  # BITIDY_CB_SLIDE carriage position per arm (robot x, m)
            "slide_target": torch.zeros((n, 2), device=dev),  # where the carriage is driven to (track mode: the oracle)
            "stage_pose": torch.zeros((n, 2, 3), device=dev),  # stage body x, y, yaw per arm (env frame)
            "unreach_ok": torch.zeros(n, dtype=torch.bool, device=dev),  # BITIDY_CB_UNREACH start worked (this episode)
            "seen": torch.zeros(n, dtype=torch.bool, device=dev),
            # first-episode stats [.., (n, success)]
            "s_joint": torch.zeros((3, 2), dtype=torch.long, device=dev),  # by number of active slots (index 1, 2); 0 all
            "s_arm": torch.zeros((N_SLOT, 2), dtype=torch.long, device=dev),
            "s_basket": torch.zeros((N_BASKET, 2), dtype=torch.long, device=dev),
            "s_type": torch.zeros((2, 2), dtype=torch.long, device=dev),
            "s_depth": torch.zeros((3, 2), dtype=torch.long, device=dev),
            "s_type_depth": torch.zeros((2, 3, 2), dtype=torch.long, device=dev),
            "funnel": torch.zeros(len(FLAGS) + 2, dtype=torch.long, device=dev),
            "fallback": 0,
            "sampled": 0,
            "swapped": 0,
        }
    return env._cb


def _geo_t(dev):
    return {k: torch.tensor([CUP_GEO[k], BOWL_GEO[k]], device=dev, dtype=torch.float32)
            for k in ("r_top", "r_bot", "h", "rim", "pitch", "pitch_max", "r_in", "t")}


_TYPE = {}


def obj_type(dev) -> torch.Tensor:
    key = str(dev)
    if key not in _TYPE:
        _TYPE[key] = torch.tensor(OBJ_TYPE, device=dev)
    return _TYPE[key]


def _pick(stacked: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return stacked[torch.arange(stacked.shape[0], device=stacked.device), idx]


def command(env) -> torch.Tensor:
    """(n, 2, 3): per arm slot (0 left, 1 right): object, basket, active."""
    return _state(env)["cmd"]


def slot_active(env, s: int) -> torch.Tensor:
    return command(env)[:, s, 2] == 1


def objs_pos(env) -> torch.Tensor:
    o = env.scene.env_origins
    return torch.stack([env.scene[f"obj{i}"].data.root_pos_w.torch - o for i in range(N_OBJ)], 1)


def objs_quat(env) -> torch.Tensor:
    return torch.stack([env.scene[f"obj{i}"].data.root_quat_w.torch for i in range(N_OBJ)], 1)


def objs_vel(env) -> torch.Tensor:
    return torch.stack([env.scene[f"obj{i}"].data.root_lin_vel_w.torch for i in range(N_OBJ)], 1)


def baskets(env) -> torch.Tensor:
    """(n, 3, 3) basket x, y (sim) and yaw (as placed)."""
    o = env.scene.env_origins[:, :2]
    xy = torch.stack([env.scene[f"basket{j}"].data.root_pos_w.torch[:, :2] - o for j in range(N_BASKET)], 1)
    return torch.cat((xy, _state(env)["basket"][..., 2:]), -1)


def to_basket(b: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    d = xy - b[..., :2]
    c, s = torch.cos(b[..., 2]), torch.sin(b[..., 2])
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


def from_basket(b: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(b[..., 2]), torch.sin(b[..., 2])
    return b[..., :2] + torch.stack((c * uv[..., 0] - s * uv[..., 1], s * uv[..., 0] + c * uv[..., 1]), -1)


def zone_center(b: torch.Tensor, typ: torch.Tensor) -> torch.Tensor:
    u = torch.where(typ == CUP, ZONE_U[CUP], ZONE_U[BOWL]).to(b.dtype)
    return from_basket(b, torch.stack((u, torch.zeros_like(u)), -1))


def tilt(quat: torch.Tensor) -> torch.Tensor:
    x, y = quat[..., 0], quat[..., 1]
    return torch.acos((1 - 2 * (x * x + y * y)).clamp(-1.0, 1.0))


def slot_obj(env, s: int) -> torch.Tensor:
    return command(env)[:, s, 0]


def slot_type(env, s: int) -> torch.Tensor:
    return obj_type(env.device)[slot_obj(env, s)]


def slot_pos(env, s: int, pos: torch.Tensor | None = None) -> torch.Tensor:
    return _pick(objs_pos(env) if pos is None else pos, slot_obj(env, s))


def slot_quat(env, s: int) -> torch.Tensor:
    return _pick(objs_quat(env), slot_obj(env, s))


def slot_basket(env, s: int) -> torch.Tensor:
    return _pick(baskets(env), command(env)[:, s, 1])


def commanded(env) -> torch.Tensor:
    """(n, 6) bool: objects named by an active slot."""
    cmd = command(env)
    ar = torch.arange(N_OBJ, device=env.device).view(1, 1, -1)
    return ((cmd[..., 0:1] == ar) & (cmd[..., 2:3] == 1)).any(1)


def stack_members(env, s: int) -> torch.Tensor:
    """(n, 6) bool: vessels that started in slot s's zone (same basket, same type), commanded ones excluded."""
    st = _state(env)
    typ = obj_type(env.device)
    same = typ.unsqueeze(0) == slot_type(env, s).unsqueeze(-1)
    zone = command(env)[:, s, 1:2]
    if RACK:
        zone = torch.where(slot_type(env, s).unsqueeze(-1) == CUP, torch.full_like(zone, RACK_LOC), zone)
    return (st["loc"] == zone) & same & ~commanded(env) & slot_active(env, s).unsqueeze(-1)


def rack_slot(env, s: int) -> torch.Tensor:
    """(n,) bool: slot s's target is the cup rack (BITIDY_CB_RACK and a cup)."""
    return slot_type(env, s) == CUP if RACK else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def nest_target(env, s: int, pos: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slot s's goal: stack axis xy (n, 2), nominal origin z (n,), depth (n,). Depth 0: zone centre on the floor; else on
    the top vessel of the zone's stack (its current pose)."""
    st = _state(env)
    pos = objs_pos(env) if pos is None else pos
    typ = slot_type(env, s)
    g = _geo_t(env.device)
    members = stack_members(env, s)
    depth = members.sum(-1)
    top = torch.where(members, st["level"], -1).argmax(-1)
    top_pos = _pick(pos, top)
    zc = zone_center(slot_basket(env, s), typ)
    has = depth > 0
    axis = torch.where(has.unsqueeze(-1), top_pos[:, :2], zc)
    z = torch.where(has, top_pos[:, 2] + g["pitch"][typ], torch.full_like(zc[:, 0], FLOOR_Z))
    if RACK:
        rk = rack_slot(env, s)
        axis = torch.where(rk.unsqueeze(-1), axis.new_tensor(RACK_XY).expand_as(axis), axis)
        z = torch.where(rk & ~has, torch.full_like(z, RACK_FLOOR_Z), z)
    return axis, z, depth


# ---------------------------------------------------------------- predicates


def rim_center(env, s: int) -> torch.Tensor:
    q = slot_quat(env, s)
    up = torch.zeros((q.shape[0], 3), device=env.device)
    up[:, 2] = _geo_t(env.device)["rim"][slot_type(env, s)]
    return slot_pos(env, s) + quat_apply(q, up)


def jaw_points(env, arm: str) -> list[torch.Tensor]:
    """Fixed tip, moving tip, pad centre of ``arm`` (env frame)."""
    robot = env.scene[arm]
    pts = []
    for body, offset in (("gripper", base.FIXED_FINGERTIP_OFFSET), ("moving_jaw_so101_v1", base.MOVING_FINGERTIP_OFFSET)):
        i = robot.find_bodies(body)[0][0]
        pos, quat = robot.data.body_pos_w.torch[:, i], robot.data.body_quat_w.torch[:, i]
        pts.append(pos + quat_apply(quat, pos.new_tensor(offset).expand_as(pos)) - env.scene.env_origins)
    pts.append(0.5 * (pts[0] + pts[1]))
    return pts


def near_rim(env, s: int) -> torch.Tensor:
    """Slot s's arm has its pads at slot s's vessel rim."""
    rc = rim_center(env, s)
    pad = pad_center(env, ARMS[s])
    r = _geo_t(env.device)["r_top"][slot_type(env, s)]
    radial = torch.linalg.vector_norm(pad[:, :2] - rc[:, :2], dim=-1)
    return ((radial - r).abs() < 0.015) & ((pad[:, 2] - rc[:, 2]).abs() < 0.025)


def held(env, s: int) -> torch.Tensor:
    lifted = slot_pos(env, s)[:, 2] > _pick(_state(env)["ref"], slot_obj(env, s))[:, 2] + 0.008
    return near_rim(env, s) & lifted & slot_active(env, s)


def jaws_clear(env, s: int) -> torch.Tensor:
    p = slot_pos(env, s)
    typ = slot_type(env, s)
    g = _geo_t(env.device)
    r, top = g["r_top"][typ] + JAW_CLEAR, p[:, 2] + g["rim"][typ] + JAW_CLEAR
    inside = torch.zeros_like(typ, dtype=torch.bool)
    for arm in ARMS:
        for q in jaw_points(env, arm):
            inside |= (torch.linalg.vector_norm(q[:, :2] - p[:, :2], dim=-1) < r) & (q[:, 2] < top) & (q[:, 2] > p[:, 2] - 0.01)
    return ~inside


def placed_ok(env, s: int, pos: torch.Tensor | None = None) -> torch.Tensor:
    pos = objs_pos(env) if pos is None else pos
    p = slot_pos(env, s, pos)
    typ = slot_type(env, s)
    g = _geo_t(env.device)
    axis, z, depth = nest_target(env, s, pos)
    dxy = torch.linalg.vector_norm(p[:, :2] - axis, dim=-1)
    xy_ok = torch.where(depth > 0, dxy < NEST_XY, dxy < ZONE_XY)
    if RACK:
        xy_ok = torch.where(rack_slot(env, s), dxy < RACK_XY_TOL, xy_ok)
    z_ok = (p[:, 2] > z - Z_TOL) & (p[:, 2] < z + (g["pitch_max"] - g["pitch"])[typ] + Z_TOL)
    speed = torch.linalg.vector_norm(_pick(objs_vel(env), slot_obj(env, s)), dim=-1)
    return xy_ok & z_ok & (tilt(slot_quat(env, s)) < TILT_MAX) & (speed < 0.05)


def in_baskets(env, p: torch.Tensor, margin: float = 0.01, z_above: float = 0.07) -> torch.Tensor:
    """(n, 3) bool: point p (n, 3) inside basket j's footprint (+ margin) and below its rim + z_above."""
    uv = to_basket(baskets(env), p[:, None, :2])
    half = p.new_tensor((IN_L / 2 + margin, IN_W / 2 + margin))
    return (uv.abs() < half).all(-1) & (p[:, 2:3] < B_TOP_Z + z_above)


def _clearance(b: torch.Tensor, xy: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Rim-to-inner-wall clearance (m) of a vessel of top radius r centred at xy in basket b (negative: over the wall)."""
    uv = to_basket(b, xy).abs()
    return torch.minimum(IN_L / 2 - uv[..., 0], IN_W / 2 - uv[..., 1]) - r


DIAG_KEYS = ("tilt", "dxy", "dz", "in_cmd", "in_any", "held", "placed_ok", "clear", "tclear", "speed")


def _diag_features(env, s: int, pos: torch.Tensor) -> torch.Tensor:
    """(n, len(DIAG_KEYS)) end-of-step state of slot s's vessel, for the failure classification."""
    p = slot_pos(env, s, pos)
    typ = slot_type(env, s)
    g = _geo_t(env.device)
    axis, z, _ = nest_target(env, s, pos)
    b = slot_basket(env, s)
    inb = in_baskets(env, p)
    in_cmd = _pick(inb, command(env)[:, s, 1])
    speed = torch.linalg.vector_norm(_pick(objs_vel(env), slot_obj(env, s)), dim=-1)
    return torch.stack((tilt(slot_quat(env, s)), torch.linalg.vector_norm(p[:, :2] - axis, dim=-1), p[:, 2] - z,
                        in_cmd.float(), inb.any(-1).float(), held(env, s).float(), placed_ok(env, s, pos).float(),
                        _clearance(b, p[:, :2], g["r_top"][typ]), _clearance(b, axis, g["r_top"][typ]), speed), -1)


def other_moved(env) -> torch.Tensor:
    st = _state(env)
    d = torch.linalg.vector_norm(objs_pos(env) - st["ref"], dim=-1)
    free = ~commanded(env) & ~stack_members(env, 0) & ~stack_members(env, 1)
    started = env.episode_length_buf >= SETTLE_STEPS
    return ((d > OTHER_TOL) & free).any(-1) & started


# ---------------------------------------------------------------- progress


class CupBasketProgress:
    def __init__(self, num_envs: int, device):
        self.flags = torch.zeros((num_envs, len(FLAGS)), dtype=torch.bool, device=device)
        self.held_count = torch.zeros((num_envs, N_SLOT), dtype=torch.long, device=device)
        self.stable_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.slot_stable = torch.zeros((num_envs, N_SLOT), dtype=torch.long, device=device)
        self.slot_ok = torch.zeros((num_envs, N_SLOT), dtype=torch.bool, device=device)
        self.success = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.cmd = torch.zeros((num_envs, N_SLOT, 3), dtype=torch.long, device=device)
        if DIAG:  # end-of-step slot state (BITIDY_CB_DIAG); the termination reset reads the last one
            self.diag = torch.zeros((num_envs, N_SLOT, len(DIAG_KEYS)), device=device)

    def __getattr__(self, name):
        if name in FLAGS:
            return self.flags[:, FLAGS.index(name)]
        raise AttributeError(name)

    def stage(self, s: int, name: str) -> torch.Tensor:
        return self.flags[:, 5 * s + _STAGES.index(name)]

    def reset(self, ids) -> None:
        self.flags[ids] = False
        self.held_count[ids] = 0
        self.stable_count[ids] = 0
        self.slot_stable[ids] = 0
        self.slot_ok[ids] = False
        self.success[ids] = False

    def update(self, env: ManagerBasedRLEnv) -> None:
        st = _state(env)
        settling = env.episode_length_buf < SETTLE_STEPS
        pos = objs_pos(env)
        st["ref"] = torch.where(settling.view(-1, 1, 1), pos, st["ref"])
        self.cmd = st["cmd"].clone()
        moved = other_moved(env)
        new = torch.zeros_like(self.flags)
        all_done = ~moved & (self.cmd[:, :, 2] == 1).any(-1)
        for s in range(N_SLOT):
            act = slot_active(env, s)
            h = held(env, s) & ~settling
            self.held_count[:, s] = torch.where(h, self.held_count[:, s] + 1, 0)
            p = slot_pos(env, s, pos)
            ref = _pick(st["ref"], slot_obj(env, s))
            axis, _, _ = nest_target(env, s, pos)
            grasp = self.held_count[:, s] >= 3
            lift = self.stage(s, "grasp") & h & (p[:, 2] > ref[:, 2] + LIFT)
            over = self.stage(s, "lift") & h & (torch.linalg.vector_norm(p[:, :2] - axis, dim=-1) < OVER_XY)
            ok = placed_ok(env, s, pos)
            placed = self.stage(s, "over") & ok
            clear = jaws_clear(env, s)
            released = self.stage(s, "placed") & ok & clear
            new[:, 5 * s: 5 * s + 5] = torch.stack((grasp, lift, over, placed, released), -1) & act.unsqueeze(-1)
            done = self.stage(s, "over") & ok & clear
            self.slot_stable[:, s] = torch.where(done, self.slot_stable[:, s] + 1, 0)
            self.slot_ok[:, s] |= self.slot_stable[:, s] >= STABLE_STEPS
            all_done &= done | ~act
        new[:, -1] = moved
        if os.environ.get("BITIDY_CB_LOG"):
            first = (moved & ~self.other_moved).nonzero().squeeze(-1)
            if len(first):
                d = torch.linalg.vector_norm(pos - st["ref"], dim=-1)
                for e in first.tolist()[:20]:
                    print(f"BITIDY_CB_MOVED env={e} t={int(env.episode_length_buf[e])} obj={int(d[e].argmax())} "
                          f"loc={st['loc'][e].tolist()} d={[round(v, 3) for v in d[e].tolist()]} cmd={st['cmd'][e].tolist()} "
                          f"flags={self.flags[e].int().tolist()}", flush=True)
        if LOG2:
            _log2(self, env, pos, st, settling)
        self.flags |= new
        if DIAG:
            self.diag = torch.stack([_diag_features(env, s, pos) for s in range(N_SLOT)], 1)
        self.stable_count = torch.where(all_done, self.stable_count + 1, 0)
        self.success |= self.stable_count >= STABLE_STEPS


LOG2 = bool(os.environ.get("BITIDY_CB_LOG2"))
TIP_LOG = _f("BITIDY_CB_TIP_LOG", 0.6)


def _log2(p: "CupBasketProgress", env, pos: torch.Tensor, st: dict, settling: torch.Tensor) -> None:
    """Eval-only cause logging (BITIDY_CB_LOG2). BITIDY_CB_BUMP: first time a free vessel moves > 5 mm, distances
    (horizontal gap to its rim, height above its rim) from each arm's jaws, each arm's lowest nearby link and each held
    vessel. BITIDY_CB_TIP: first time a commanded vessel tilts > TILT_MAX, its state."""
    n, dev = env.num_envs, env.device
    if not hasattr(p, "l2_bump"):
        p.l2_bump = torch.zeros((n, N_OBJ), dtype=torch.bool, device=dev)
        p.l2_tip = torch.zeros((n, N_SLOT), dtype=torch.bool, device=dev)
    fresh = env.episode_length_buf <= 1
    p.l2_bump[fresh] = False
    p.l2_tip[fresh] = False
    g = _geo_t(dev)
    typ = obj_type(dev)
    r_o, rim_o = g["r_top"][typ], g["rim"][typ]
    stage = [p.flags[:, 5 * s: 5 * s + 5].sum(-1) for s in range(N_SLOT)]
    names = ("reach",) + _STAGES

    def gap(pts, e, o):  # pts (k, 3): min horizontal gap to vessel o's rim, and height of that point above the rim
        dxy = torch.linalg.vector_norm(pts[:, :2] - pos[e, o, :2], dim=-1) - r_o[o]
        i = int(dxy.argmin())
        return round(float(dxy[i]), 3), round(float(pts[i, 2] - pos[e, o, 2] - rim_o[o]), 3)

    d = torch.linalg.vector_norm(pos - st["ref"], dim=-1)
    free = ~commanded(env) & ~stack_members(env, 0) & ~stack_members(env, 1)
    hit = (d > 0.005) & free & ~settling.unsqueeze(-1) & ~p.l2_bump
    if hit.any():
        jaws = {a: torch.stack(jaw_points(env, a), 1) for a in ARMS}
        links = {a: env.scene[a].data.body_pos_w.torch - env.scene.env_origins.unsqueeze(1) for a in ARMS}
        for e, o in hit.nonzero().tolist()[:40]:
            rec = {"t": int(env.episode_length_buf[e]), "obj": o, "typ": int(typ[o]), "loc": int(st["loc"][e, o]),
                   "stage": [names[int(stage[s][e])] for s in range(N_SLOT)]}
            for s, a in enumerate(ARMS):
                rec[f"jaw{s}"] = gap(jaws[a][e], e, o)
                rec[f"link{s}"] = gap(links[a][e], e, o)
                if bool(slot_active(env, s)[e]):
                    so = int(command(env)[e, s, 0])
                    dxy = float(torch.linalg.vector_norm(pos[e, so, :2] - pos[e, o, :2])) - float(r_o[so] + r_o[o])
                    rec[f"ves{s}"] = (round(dxy, 3), round(float(pos[e, so, 2] - pos[e, o, 2] - rim_o[o]), 3),
                                      bool(held(env, s)[e]))
            print("BITIDY_CB_BUMP " + str(rec), flush=True)
        p.l2_bump |= hit
    # per-slot carry / release / grasp-attempt state (aggregated per failure class in _diag_account)
    if not hasattr(p, "l2_ng"):
        p.l2_ng = torch.zeros((n, N_SLOT, 3), device=dev)  # min pad-to-rim distance, max push before grasp, closed-on-air steps
        p.l2_ht = torch.zeros((n, N_SLOT), device=dev)  # max tilt while held
        p.l2_rel = torch.full((n, N_SLOT, 5), -1.0, device=dev)  # first release: tilt, dxy, dz, clearance, in target
        p.l2_was = torch.zeros((n, N_SLOT), dtype=torch.bool, device=dev)
    p.l2_ng[fresh] = p.l2_ng.new_tensor((1.0, 0.0, 0.0))
    p.l2_ht[fresh] = 0.0
    p.l2_rel[fresh] = -1.0
    p.l2_was[fresh] = False
    act = env.action_manager.action
    for s in range(N_SLOT):
        tl = tilt(slot_quat(env, s))
        sp = slot_pos(env, s, pos)
        ax, zt, _ = nest_target(env, s, pos)
        styp = slot_type(env, s)
        ref = _pick(st["ref"], slot_obj(env, s))
        pad = torch.stack(jaw_points(env, ARMS[s]), 1).mean(1)
        dist = torch.sqrt((torch.linalg.vector_norm(pad[:, :2] - sp[:, :2], dim=-1) - g["r_top"][styp]) ** 2
                          + (pad[:, 2] - sp[:, 2] - g["rim"][styp]) ** 2)
        act_s = slot_active(env, s) & ~settling
        pre = act_s & ~p.stage(s, "grasp")
        p.l2_ng[:, s, 0] = torch.where(act_s, torch.minimum(p.l2_ng[:, s, 0], dist), p.l2_ng[:, s, 0])
        p.l2_ng[:, s, 1] = torch.where(pre, torch.maximum(p.l2_ng[:, s, 1], torch.linalg.vector_norm(sp[:, :2] - ref[:, :2], dim=-1)),
                                       p.l2_ng[:, s, 1])
        hs = held(env, s) & act_s
        p.l2_ng[:, s, 2] += (pre & (act[:, 6 * s + 5] < 0) & ~hs).float()
        p.l2_ht[:, s] = torch.where(hs, torch.maximum(p.l2_ht[:, s], tl), p.l2_ht[:, s])
        rel = p.l2_was[:, s] & ~hs & act_s & (p.l2_rel[:, s, 0] < 0)
        if rel.any():
            inb = _pick(in_baskets(env, sp, margin=0.0, z_above=0.05), command(env)[:, s, 1])
            f = torch.stack((tl, torch.linalg.vector_norm(sp[:, :2] - ax, dim=-1), sp[:, 2] - zt,
                             _clearance(slot_basket(env, s), sp[:, :2], g["r_top"][styp]), inb.float()), -1)
            p.l2_rel[:, s] = torch.where(rel.unsqueeze(-1), f, p.l2_rel[:, s])
        p.l2_was[:, s] = hs
        tip = (tl > TIP_LOG) & slot_active(env, s) & ~settling & ~p.l2_tip[:, s]
        if tip.any():
            b = slot_basket(env, s)
            inb = _pick(in_baskets(env, sp, margin=0.0, z_above=0.05), command(env)[:, s, 1])
            clr = _clearance(b, sp[:, :2], g["r_top"][slot_type(env, s)])
            ref = _pick(st["ref"], slot_obj(env, s))
            vel = _pick(objs_vel(env), slot_obj(env, s))
            for e in tip.nonzero().squeeze(-1).tolist()[:40]:
                so = int(command(env)[e, s, 0])
                others = [o for o in range(N_OBJ) if o != so]
                near = min(float(torch.linalg.vector_norm(pos[e, so, :2] - pos[e, o, :2])) - float(r_o[so] + r_o[o])
                           for o in others)
                other_jaw = gap(torch.stack(jaw_points(env, ARMS[1 - s]), 1)[e], e, so)
                rec = {"t": int(env.episode_length_buf[e]), "slot": s, "typ": int(slot_type(env, s)[e]),
                       "stage": names[int(stage[s][e])], "held": bool(held(env, s)[e]),
                       "dxy": round(float(torch.linalg.vector_norm(sp[e, :2] - ax[e])), 3), "dz": round(float(sp[e, 2] - zt[e]), 3),
                       "htilt": round(float(p.l2_ht[e, s]), 2), "rel": [round(float(v), 3) for v in p.l2_rel[e, s].tolist()],
                       "lift": round(float(sp[e, 2] - ref[e, 2]), 3), "in_tgt": bool(inb[e]),
                       "clr": round(float(clr[e]), 3), "speed": round(float(torch.linalg.vector_norm(vel[e])), 3),
                       "depth": int(st["depth"][e, s]), "near_ves": round(near, 3), "other_jaw": other_jaw}
                print("BITIDY_CB_TIP " + str(rec), flush=True)
            p.l2_tip[:, s] |= tip


def progress(env: ManagerBasedRLEnv) -> CupBasketProgress:
    if not hasattr(env, "_bi_progress"):
        env._bi_progress = CupBasketProgress(env.num_envs, env.device)
        env._bi_final = torch.zeros((env.num_envs, len(FLAGS) + 1), dtype=torch.bool, device=env.device)
        env._bi_flag_names = FLAGS
    return env._bi_progress


# ---------------------------------------------------------------- layout sampling


def _row(n: int, dev) -> torch.Tensor:
    """Basket poses (n, 3, 3): a row along y (LidSort's wide scheme)."""
    perm = torch.argsort(torch.rand((n, N_BASKET), device=dev), dim=-1)
    gaps = ROW_PITCH + GAP_EXTRA[0] + torch.rand((n, N_BASKET - 1), device=dev) * (GAP_EXTRA[1] - GAP_EXTRA[0])
    slot = torch.cat((torch.zeros((n, 1), device=dev), gaps.cumsum(-1)), -1)
    slot = slot - slot.mean(-1, keepdim=True)
    along = torch.gather(slot, 1, perm)
    across = (torch.rand((n, N_BASKET), device=dev) * 2 - 1) * BOX_OFF
    yaw = (torch.rand(n, device=dev) * 2 - 1) * ROW_YAW
    c, s = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
    centre = torch.tensor((ROW_X, ROW_Y), device=dev) + (torch.rand((n, 2), device=dev) * 2 - 1) * torch.tensor(ROW_JITTER, device=dev)
    xy = centre.unsqueeze(1) + torch.stack((-s * along + c * across, c * along + s * across), -1)
    byaw = yaw.unsqueeze(-1) + (torch.rand((n, N_BASKET), device=dev) * 2 - 1) * BOX_YAW
    return torch.cat((xy, byaw.unsqueeze(-1)), -1)


# BITIDY_CB_BASKET_LAYOUT=scatter (11/21, VLA data): every basket at its own random centre in SCATTER_X x SCATTER_Y and
# random yaw (0-180 deg, the box is symmetric), at least SCATTER_GAP apart (oriented-box test); an env where no
# such layout is found in `tries` draws keeps the row. Vessel starts avoid the baskets as before (_sample_objects);
# with scattered baskets the vessels may also start in the middle band (set BITIDY_CB_OBJ_Y=0,0.34).
BASKET_LAYOUT = os.environ.get("BITIDY_CB_BASKET_LAYOUT", "row")
SCATTER_X = _pair("BITIDY_CB_SCATTER_X", "0.03,0.31")
SCATTER_Y = _pair("BITIDY_CB_SCATTER_Y", "-0.28,0.28")
SCATTER_GAP = _f("BITIDY_CB_SCATTER_GAP", 0.03)


def _obb_overlap(a: torch.Tensor, b: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Oriented boxes (..., 3) = (x, y, yaw), same half extents (2,): separating-axis test -> overlap (...)."""
    axes = []
    for box in (a, b):
        c, s = torch.cos(box[..., 2]), torch.sin(box[..., 2])
        axes += [torch.stack((c, s), -1), torch.stack((-s, c), -1)]
    d = b[..., :2] - a[..., :2]
    ca, sa, cb, sb = torch.cos(a[..., 2]), torch.sin(a[..., 2]), torch.cos(b[..., 2]), torch.sin(b[..., 2])
    ua, va = torch.stack((ca, sa), -1), torch.stack((-sa, ca), -1)
    ub, vb = torch.stack((cb, sb), -1), torch.stack((-sb, cb), -1)
    overlap = torch.ones(d.shape[:-1], dtype=torch.bool, device=d.device)
    for ax in axes:
        ra = half[0] * (ua * ax).sum(-1).abs() + half[1] * (va * ax).sum(-1).abs()
        rb = half[0] * (ub * ax).sum(-1).abs() + half[1] * (vb * ax).sum(-1).abs()
        overlap &= (d * ax).sum(-1).abs() <= ra + rb
    return overlap


def _scatter(n: int, dev, tries: int = 512) -> torch.Tensor:
    """Basket poses (n, 3, 3), each basket independent (see BASKET_LAYOUT); falls back to _row per env."""
    half = torch.tensor((IN_L / 2 + B_WALL + SCATTER_GAP / 2, IN_W / 2 + B_WALL + SCATTER_GAP / 2), device=dev)
    out = torch.zeros((n, N_BASKET, 3), device=dev)
    ok_env = torch.ones(n, dtype=torch.bool, device=dev)
    rows = torch.arange(n, device=dev)
    for j in range(N_BASKET):
        r = torch.rand((n, tries, 3), device=dev)
        cand = torch.stack((SCATTER_X[0] + r[..., 0] * (SCATTER_X[1] - SCATTER_X[0]),
                            SCATTER_Y[0] + r[..., 1] * (SCATTER_Y[1] - SCATTER_Y[0]),
                            (r[..., 2] - 0.5) * math.pi), -1)
        ok = torch.ones((n, tries), dtype=torch.bool, device=dev)
        for k in range(j):
            ok &= ~_obb_overlap(cand, out[:, k:k + 1].expand(-1, tries, -1), half)
        out[:, j] = cand[rows, ok.float().argmax(-1)]
        ok_env &= ok.any(-1)
    if not bool(ok_env.all()):
        out = torch.where(ok_env.view(-1, 1, 1), out, _row(n, dev))
    return out


# BITIDY_CB_UNREACH=R (11/21, "out of reach: do not grasp" VLA demos): every COMMANDED vessel starts at least R from
# both ACTUAL arm bases (offsets included), anywhere in OBJ_X x |y| <= UNREACH_Y (still on the table, in the top view);
# st["unreach_ok"] tells whether that worked for the env (else the normal start was kept).
UNREACH = _f("BITIDY_CB_UNREACH", 0.0)
UNREACH_Y = _f("BITIDY_CB_UNREACH_Y", 0.38)


def _slide_clear(cand: torch.Tensor, base_xy: torch.Tensor, base_yaw: torch.Tensor, margin: float) -> torch.Tensor:
    """(n, T) bool: candidates (n, T, 2) clear of both arms' slide stages (SLIDE_KEEP, grown by ``margin``)."""
    ok = torch.ones(cand.shape[:2], dtype=torch.bool, device=cand.device)
    for a in range(base_xy.shape[1]):
        d = cand - base_xy[:, a].unsqueeze(1)
        c, s = torch.cos(base_yaw[:, a]).unsqueeze(1), torch.sin(base_yaw[:, a]).unsqueeze(1)
        xr, yr = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]
        for x0, x1, y0, y1 in SLIDE_KEEP_ARM[a]:
            ok &= ~((xr > x0 - margin) & (xr < x1 + margin) & (yr > y0 - margin) & (yr < y1 + margin))
    return ok


def _sample_objects(bk: torch.Tensor, skip: torch.Tensor, arm: torch.Tensor, tries: int = 768, base_xy=None,
                    base_yaw=None):
    """Table starts (n, 6, 2) for the vessels not in ``skip``: in the OBJ_X x +-OBJ_Y region, clear of every basket and
    of each other, within ``OBJ_BAND`` of base ``arm[r, i]`` (0 left, 1 right, -1 either). Falls back to the fixed
    slots per env (counted)."""
    n, dev = bk.shape[0], bk.device
    pts = torch.full((n, N_OBJ, 2), 10.0, device=dev)
    found = torch.ones(n, dtype=torch.bool, device=dev)
    rows = torch.arange(n, device=dev)
    bases = torch.tensor(BASES, device=dev)
    radius = [GEO[OBJ_TYPE[i]]["r_top"] for i in range(N_OBJ)]
    half = torch.tensor((IN_L / 2 + B_WALL, IN_W / 2 + B_WALL), device=dev)
    for i in (3, 4, 5, 0, 1, 2):
        r = torch.rand((n, tries, 2), device=dev)
        x = OBJ_X[0] + r[..., 0] * (OBJ_X[1] - OBJ_X[0])
        ay = OBJ_Y[0] + r[..., 1] * (OBJ_Y[1] - OBJ_Y[0])
        sign = torch.where(torch.rand((n, tries), device=dev) < 0.5, -1.0, 1.0)
        cand = torch.stack((x, sign * ay), -1)
        dist = torch.linalg.vector_norm(cand.unsqueeze(2) - bases.view(1, 1, 2, 2), dim=-1)  # (n, T, 2)
        inband = (dist >= OBJ_BAND[0]) & (dist <= OBJ_BAND[1])
        a = arm[:, i].view(-1, 1)
        ok = torch.where(a < 0, inband.any(-1), torch.where(a == 0, inband[..., 0], inband[..., 1]))
        if UNREACH > 0 and base_xy is not None:  # commanded vessels: out of reach of both real bases
            far_y = r[..., 1] * UNREACH_Y * sign
            far = torch.stack((x, far_y), -1)
            d_real = torch.linalg.vector_norm(far.unsqueeze(2) - base_xy.unsqueeze(1), dim=-1)  # (n, T, 2)
            far_ok = (d_real >= UNREACH).all(-1)
            cand = torch.where((a >= 0).unsqueeze(-1), far, cand)
            ok = torch.where(a >= 0, far_ok, ok)
        uv = to_basket(bk.unsqueeze(1), cand.unsqueeze(2))
        ok &= ~((uv.abs() < half + radius[i] + OBJ_BASKET_CLR).all(-1)).any(-1)
        if SLIDE and base_xy is not None and base_yaw is not None:  # not under / against the slide stages
            ok &= _slide_clear(cand, base_xy, base_yaw, radius[i] + OBJ_BASKET_CLR)
        if RACK:  # rack plate (+ margin) and the area it hides from the top camera
            rx, ry = RACK_XY
            ok &= ~(((cand[..., 0] - rx).abs() < 0.065 + radius[i] + OBJ_BASKET_CLR)
                    & (cand[..., 1] > ry - 0.065 - radius[i] - OBJ_BASKET_CLR) & (cand[..., 1] < ry + RACK_SHADOW))
        need = torch.tensor([radius[i] + radius[o] + OBJ_SEP for o in range(N_OBJ)], device=dev)
        ok &= (torch.linalg.vector_norm(cand.unsqueeze(2) - pts.unsqueeze(1), dim=-1) >= need).all(-1)
        pts[:, i] = cand[rows, ok.float().argmax(-1)]
        found &= ok.any(-1) | skip[:, i]
        pts[:, i] = torch.where(skip[:, i:i + 1], torch.full_like(pts[:, i], 10.0), pts[:, i])
    fixed = torch.tensor(FIXED_SLOTS, device=dev).expand(n, -1, -1)
    pts = torch.where(found.view(-1, 1, 1), pts, fixed)
    return pts, ~found


def _plan(n: int, fixed_slots: bool) -> tuple[list, list, list, list, list]:
    """Per env (python, CPU): command pairs [(k, j)] (1 or 2), loc, level, depth per pair, intended arm per object."""
    cmds, locs, levels, depths, arms = [], [], [], [], []
    for _ in range(n):
        if FIXED_CMD:
            v = [int(x) for x in FIXED_CMD.split(",")]
            pairs = [(v[0], v[1])] + ([(v[2], v[3])] if len(v) > 3 and v[2] >= 0 else [])
        else:
            single = random.random() < P_SINGLE
            ks = random.sample(range(N_OBJ), 1 if single else 2)
            if RACK and len(ks) == 2 and OBJ_TYPE[ks[0]] == CUP and OBJ_TYPE[ks[1]] == CUP:  # one cup per instruction
                ks[1] = random.choice([o for o in range(N_OBJ) if OBJ_TYPE[o] == BOWL])
            pairs = []
            for k in ks:
                j = random.randrange(N_BASKET)
                if pairs and OBJ_TYPE[k] == OBJ_TYPE[pairs[0][0]] and j == pairs[0][1]:  # never the same zone
                    j = random.choice([b for b in range(N_BASKET) if b != j])
                pairs.append((k, j))
        cmd_objs = {k for k, _ in pairs}
        loc, level = [-1] * N_OBJ, [0] * N_OBJ
        pre = random.random() < PRESORT
        stacks: dict = {}
        dlist = []
        for k, j in pairs:
            tk = OBJ_TYPE[k]
            pool = [o for o in range(N_OBJ) if OBJ_TYPE[o] == tk and o not in cmd_objs and loc[o] < 0]
            random.shuffle(pool)
            d = random.choices(range(len(DEPTH_P)), weights=DEPTH_P)[0] if pre else 0
            d = min(d, len(pool))
            zone = RACK_LOC if RACK and tk == CUP else j
            stacks[(zone, tk)] = pool[:d]
            for lv, o in enumerate(pool[:d]):
                loc[o], level[o] = zone, lv
            dlist.append(d)
        if pre:
            zones = {(j, OBJ_TYPE[k]) for k, j in pairs}
            rest = [o for o in range(N_OBJ) if o not in cmd_objs and loc[o] < 0]
            random.shuffle(rest)
            for o in rest:
                if RACK and OBJ_TYPE[o] == CUP:  # cups only ever go into the rack
                    continue
                if random.random() < PRESORT_OTHER:
                    choices = [b for b in range(N_BASKET) if (b, OBJ_TYPE[o]) not in zones]
                    b = random.choice(choices)
                    s = stacks.setdefault((b, OBJ_TYPE[o]), [])
                    loc[o], level[o] = b, len(s)
                    s.append(o)
        # Intended arm: pair 0 -> left, pair 1 -> right (single: random arm); the env re-assigns by distance anyway.
        arm = [-1] * N_OBJ
        if fixed_slots:
            arm = list(FIXED_ARM)
        elif len(pairs) == 2:
            arm[pairs[0][0]], arm[pairs[1][0]] = 0, 1
        else:
            arm[pairs[0][0]] = random.randrange(2)
        cmds.append(pairs)
        locs.append(loc)
        levels.append(level)
        depths.append(dlist)
        arms.append(arm)
    return cmds, locs, levels, depths, arms


def _place_bases(env, ids: torch.Tensor) -> None:
    st = _state(env)
    n, dev = len(ids), env.device
    for a, name in enumerate(ARMS):
        dxy = (torch.rand((n, 2), device=dev) * 2 - 1) * BASE_JITTER
        dyaw = (torch.rand(n, device=dev) * 2 - 1) * BASE_YAW
        back = torch.rand(n, device=dev) * BASE_BACK  # left arm faces +x, right arm -x: back = away from the other
        dxy[:, 0] += -back if a == 0 else back
        dxy[:, 1] += (torch.rand(n, device=dev) * 2 - 1) * BASE_SIDE
        dz = torch.full((n,), SLIDE_DZ, device=dev) if SLIDE else torch.rand(n, device=dev) * BASE_UP
        st["base_off"][ids, 3 * a: 3 * a + 2] = dxy
        st["base_off"][ids, 3 * a + 2] = dyaw
        st["base_dz"][ids, a] = dz
        if not SLIDE and BASE_JITTER <= 0 and BASE_YAW <= 0 and BASE_BACK <= 0 and BASE_SIDE <= 0 and BASE_UP <= 0:
            continue
        yaw = _ARM_YAW0[name] + dyaw
        pose = torch.zeros((n, 7), device=dev)
        pose[:, :2] = torch.tensor(BASES[a], device=dev) + dxy
        pose[:, 2] = dz
        pose[:, 5], pose[:, 6] = torch.sin(yaw / 2), torch.cos(yaw / 2)
        pose[:, :3] += env.scene.env_origins[ids]
        env.scene[name].write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)


def _place_slides(env, ids: torch.Tensor, cmd: list, xy: torch.Tensor, bk: torch.Tensor) -> None:
    """BITIDY_CB_SLIDE reset: stage bodies where the bases stand, carriages at the start position q0 (track: home +-noise;
    mid: abreast of the middle of the commanded vessel and its destination; a number: that q), target = q0."""
    st = _state(env)
    n, dev = len(ids), env.device
    off = st["base_off"][ids].view(n, 2, 3)
    q = torch.full((n, 2), SLIDE_Q, device=dev)
    if SLIDE_MODE == "mid" and UNREACH <= 0:
        typ = obj_type(dev).view(-1)
        for r in range(n):
            for a in range(2):
                k, j, act = cmd[r][a]
                if not act:
                    continue
                yaw = _ARM_YAW0[ARMS[a]] + float(off[r, a, 2])
                dest = torch.tensor(RACK_XY, device=dev) if RACK and int(typ[k]) == CUP else bk[r, j, :2]
                mid = 0.5 * (xy[r, k] + dest) - (torch.tensor(BASES[a], device=dev) + off[r, a, :2])
                q[r, a] = mid[0] * math.cos(yaw) + mid[1] * math.sin(yaw)  # along the robot x axis
    if SLIDE_MODE in ("mid", "track"):
        q += (torch.rand((n, 2), device=dev) * 2 - 1) * SLIDE_NOISE
    q = q.clamp(-SLIDE_MAX, SLIDE_MAX)
    st["slide_q"][ids] = q
    st["slide_target"][ids] = q
    origins = env.scene.env_origins[ids]
    for a, name in enumerate(ARMS):
        yaw = _ARM_YAW0[name] + off[:, a, 2]
        st["stage_pose"][ids, a, :2] = torch.tensor(BASES[a], device=dev) + off[:, a, :2]
        st["stage_pose"][ids, a, 2] = yaw
        stage = torch.zeros((n, 7), device=dev)
        stage[:, :2] = st["stage_pose"][ids, a, :2]
        stage[:, 2] = SLIDE_DZ
        stage[:, 5], stage[:, 6] = torch.sin(yaw / 2), torch.cos(yaw / 2)
        stage[:, :3] += origins
        env.scene[f"slide_{name}"].write_root_pose_to_sim_index(root_pose=stage, env_ids=ids)
    if SLIDE_JOINT:  # real prismatic joint: the roots stay on the stage, q goes into the joint (no per-step teleport)
        slide_joint_write(env, ids, q)
        return
    _slide_write(env, ids)
    if not getattr(env, "_slide_hooked", False):  # move the carriages before every physics step (scene.write_data_to_sim)
        env._slide_hooked = True
        inner = env.scene.write_data_to_sim

        def write_data_to_sim(*args, **kwargs):
            slide_step(env)
            return inner(*args, **kwargs)

        env.scene.write_data_to_sim = write_data_to_sim


def slide_joint_write(env, ids: torch.Tensor, q: torch.Tensor) -> None:
    """BITIDY_CB_SLIDE_JOINT: set the prismatic ``slide`` joint of both arms to q (n, 2) (state + target, zero speed)."""
    st = _state(env)
    st["slide_q"][ids] = q
    st["slide_target"][ids] = q
    for a, name in enumerate(ARMS):
        robot = env.scene[name]
        jid = robot.find_joints("slide")[0]
        val = q[:, a:a + 1].contiguous()
        robot.write_joint_position_to_sim_index(position=val, joint_ids=jid, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(val), joint_ids=jid, env_ids=ids)
        robot.set_joint_position_target_index(target=val, joint_ids=jid, env_ids=ids)


def _slide_write(env, ids: torch.Tensor) -> None:
    """Arm roots = stage pose + slide_q along the robot x axis (env rows ``ids``)."""
    st = _state(env)
    n, dev = len(ids), env.device
    for a, name in enumerate(ARMS):
        sp = st["stage_pose"][ids, a]
        q = st["slide_q"][ids, a]
        root = torch.zeros((n, 7), device=dev)
        root[:, 0] = sp[:, 0] + q * torch.cos(sp[:, 2])
        root[:, 1] = sp[:, 1] + q * torch.sin(sp[:, 2])
        root[:, 2] = SLIDE_DZ
        root[:, 5], root[:, 6] = torch.sin(sp[:, 2] / 2), torch.cos(sp[:, 2] / 2)
        root[:, :3] += env.scene.env_origins[ids]
        env.scene[name].write_root_link_pose_to_sim_index(root_pose=root, env_ids=ids)


def slide_step(env) -> None:
    """Before each physics step: every carriage moves toward its target at <= SLIDE_SPEED (T8 x 8 lead, NEMA17)."""
    st = _state(env)
    err = st["slide_target"] - st["slide_q"]
    if float(err.abs().max()) < 1e-6:
        return
    dq = err.clamp(-SLIDE_SPEED * env.physics_dt, SLIDE_SPEED * env.physics_dt)
    st["slide_q"] += dq
    ids = (dq.abs() > 0).any(-1).nonzero().squeeze(-1)
    _slide_write(env, ids)


SLIDE_REACH_R = _f("BITIDY_CB_SLIDE_R", 0.20)  # preferred horizontal distance pan axis -> point (m)
_PAN_XY = (0.0222, 0.0028)  # pan axis in the robot (base link) frame (cad/base/orig_base_so101_v2_robot_mm.stl)


def slide_set_target(env, arm: int, xy: torch.Tensor, mask: torch.Tensor) -> None:
    """Oracle: drive arm ``arm``'s carriage so the points ``xy`` (n, 2, env frame) end up SLIDE_REACH_R from the pan axis,
    on the side they are on (straight ahead if they are farther out than that), where ``mask`` (track mode). Abreast of
    a close vessel would leave it right under the raised base, out of the jaws' reach."""
    if not SLIDE or SLIDE_MODE != "track":
        return
    st = _state(env)
    sp = st["stage_pose"][:, arm]
    c, s = torch.cos(sp[:, 2]), torch.sin(sp[:, 2])
    d = xy - sp[:, :2]
    lat = d[:, 0] * c + d[:, 1] * s - _PAN_XY[0]  # along the travel, from the pan axis at q = 0
    fwd = -(-d[:, 0] * s + d[:, 1] * c - _PAN_XY[1])  # the arm reaches along -y_r
    side = torch.sqrt((SLIDE_REACH_R ** 2 - fwd ** 2).clamp(min=0.0))
    q = (lat - torch.where(lat >= 0, side, -side)).clamp(-SLIDE_MAX, SLIDE_MAX)
    st["slide_target"][:, arm] = torch.where(mask, q, st["slide_target"][:, arm])


def base_offsets(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _state(env)["base_off"]


def _pick_rows(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return t[torch.arange(t.shape[0], device=t.device).unsqueeze(-1), idx]


def reset_objects(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Reset event: basket row, instruction (1-2 pairs), partly done stacks, vessel starts, arm assignment."""
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice) else env_ids
    n, dev = len(ids), env.device
    st = _state(env)
    # The reset event runs BEFORE the termination terms' reset (cup_basket_success logs the ending episode there), so
    # keep the ending episode's placement for the logs (11/22 fix: the geometry log / depth stats read the new one).
    for k in ("base_off", "base_dz", "basket", "ref", "depth"):
        if "prev_" + k not in st:
            st["prev_" + k] = st[k].clone()
        st["prev_" + k][ids] = st[k][ids]
    bk = _scatter(n, dev) if BASKET_LAYOUT == "scatter" else _row(n, dev)
    st["basket"][ids] = bk
    _place_bases(env, ids)
    pairs, locs, levels, depths, arms = _plan(n, OBJ_MODE == "fixed")
    loc = torch.tensor(locs, device=dev)
    level = torch.tensor(levels, device=dev)
    st["loc"][ids], st["level"][ids] = loc, level
    if OBJ_MODE == "fixed":
        xy = torch.tensor(FIXED_SLOTS, device=dev).expand(n, -1, -1).clone()
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
    else:
        real_bases = torch.tensor(BASES, device=dev).unsqueeze(0) + st["base_off"][ids].view(n, 2, 3)[..., :2]
        real_yaw = torch.tensor([_ARM_YAW0[a] for a in ARMS], device=dev) + st["base_off"][ids].view(n, 2, 3)[..., 2]
        xy, fell = _sample_objects(bk, (loc >= 0) | (loc == RACK_LOC), torch.tensor(arms, device=dev), base_xy=real_bases,
                                   base_yaw=real_yaw)
        if UNREACH > 0:
            st["unreach_ok"][ids] = ~fell
    st["fallback"] += int(fell.sum())
    st["sampled"] += n
    # Arm assignment (nearest arm; both nearest the same arm -> the 2 x 2 assignment with the smaller total distance).
    bases = torch.tensor(BASES, device=dev).unsqueeze(0) + st["base_off"][ids].view(n, 2, 3)[..., :2]  # (n, 2, 2)
    dist_all = torch.linalg.vector_norm(xy.unsqueeze(2) - bases.unsqueeze(1), dim=-1).tolist()  # (n, 6, 2)
    cmd = [[[0, 0, 0], [0, 0, 0]] for _ in range(n)]
    dep = [[0, 0] for _ in range(n)]
    swapped = 0
    for r in range(n):
        pr = pairs[r]
        dist = [dist_all[r][k] for k, _ in pr]
        if len(pr) == 1:
            order = [0 if dist[0][0] <= dist[0][1] else 1]
            slots = [(order[0], 0)]
        else:
            keep = dist[0][0] + dist[1][1] <= dist[0][1] + dist[1][0]
            swapped += 0 if keep else 1
            slots = [(0, 0), (1, 1)] if keep else [(0, 1), (1, 0)]
        for a, p in slots:
            cmd[r][a] = [pr[p][0], pr[p][1], 1]
            dep[r][a] = depths[r][p]
    st["swapped"] += swapped
    if SLIDE:
        _place_slides(env, ids, cmd, xy, bk)
    st["cmd"][ids] = torch.tensor(cmd, dtype=torch.long, device=dev)
    st["depth"][ids] = torch.tensor(dep, dtype=torch.long, device=dev)
    yaw = (torch.rand((n, N_OBJ), device=dev) * 2 - 1) * math.pi
    z = torch.full((n, N_OBJ), TABLE_TOP, device=dev)
    typ = obj_type(dev)
    pitch = torch.tensor([CUP_GEO["pitch"], BOWL_GEO["pitch"]], device=dev)[typ]
    inb = loc >= 0
    b = _pick_rows(bk, loc.clamp(min=0))
    zc = zone_center(b, typ.expand(n, -1))
    stack_yaw = (torch.rand((n, N_BASKET, 2), device=dev) * 2 - 1) * math.pi
    syaw = stack_yaw[torch.arange(n, device=dev).unsqueeze(-1), loc.clamp(min=0), typ.expand(n, -1)]
    jit = (torch.rand((n, N_OBJ, 2), device=dev) * 2 - 1) * STACK_JITTER
    xy = torch.where(inb.unsqueeze(-1), zc + jit, xy)
    z = torch.where(inb, FLOOR_Z + level * pitch + 0.0005, z)
    if RACK:
        inr = loc == RACK_LOC
        xy = torch.where(inr.unsqueeze(-1), torch.tensor(RACK_XY, device=dev).expand_as(xy), xy)
        z = torch.where(inr, RACK_FLOOR_Z + level * pitch + 0.0005, z)
    yaw = torch.where(inb, syaw + (torch.rand((n, N_OBJ), device=dev) * 2 - 1) * 0.02, yaw)
    origins = env.scene.env_origins[ids]
    zeros = torch.zeros((n, 6), device=dev)
    for j in range(N_BASKET):
        pose = torch.zeros((n, 7), device=dev)
        pose[:, :2] = bk[:, j, :2]
        pose[:, 2] = TABLE_TOP
        pose[:, 5], pose[:, 6] = torch.sin(bk[:, j, 2] / 2), torch.cos(bk[:, j, 2] / 2)
        pose[:, :3] += origins
        env.scene[f"basket{j}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.scene[f"basket{j}"].write_root_velocity_to_sim_index(root_velocity=zeros, env_ids=ids)
    for i in range(N_OBJ):
        pose = torch.zeros((n, 7), device=dev)
        pose[:, :2] = xy[:, i]
        pose[:, 2] = z[:, i]
        pose[:, 5], pose[:, 6] = torch.sin(yaw[:, i] / 2), torch.cos(yaw[:, i] / 2)
        st["ref"][ids, i] = pose[:, :3]
        pose[:, :3] += origins
        env.scene[f"obj{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        env.scene[f"obj{i}"].write_root_velocity_to_sim_index(root_velocity=zeros, env_ids=ids)


# ---------------------------------------------------------------- observations


def _noise(t: torch.Tensor, on: bool, std: float | None = None) -> torch.Tensor:
    std = OBS_NOISE if std is None else std
    return t + torch.randn_like(t) * std if on and std > 0 else t


def _yaw_noise(q: torch.Tensor, on: bool) -> torch.Tensor:
    if not on or OBS_YAW_NOISE <= 0:
        return q
    a = torch.randn(q.shape[:-1], device=q.device) * OBS_YAW_NOISE
    dq = torch.stack((torch.zeros_like(a), torch.zeros_like(a), torch.sin(a / 2), torch.cos(a / 2)), -1)
    return quat_mul(dq.reshape(-1, 4), q.reshape(-1, 4)).reshape(q.shape)


def scene_state(env: ManagerBasedRLEnv, noisy: bool = False) -> torch.Tensor:
    """All vessel poses (6 x pos+quat = 42), all baskets (3 x x, y, cos yaw, sin yaw = 12): 54."""
    n = env.num_envs
    bk = baskets(env)
    yaw = _noise(bk[..., 2], noisy, OBS_YAW_NOISE)
    b = torch.cat((_noise(bk[..., :2], noisy), torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)), -1)
    o = torch.cat((_noise(objs_pos(env), noisy), _yaw_noise(objs_quat(env), noisy)), -1)
    return torch.cat((o.reshape(n, -1), b.reshape(n, -1)), -1)


def target_relative(env: ManagerBasedRLEnv, noisy: bool = False) -> torch.Tensor:
    """Per arm slot: its vessel's rim centre relative to that arm's pads (3), its goal (stack axis, nest height) relative
    to the vessel (3), the vessel's velocity (3); zeros for an inactive slot: 18."""
    parts = []
    for s in range(N_SLOT):
        rc = _noise(rim_center(env, s), noisy)
        axis, z, _ = nest_target(env, s)
        goal = _noise(torch.cat((axis, z.unsqueeze(-1)), -1), noisy)
        p = slot_pos(env, s)
        vel = _pick(objs_vel(env), slot_obj(env, s))
        v = torch.cat((rc - pad_center(env, ARMS[s]), goal - p, vel), -1)
        parts.append(v * slot_active(env, s).unsqueeze(-1).float())
    return torch.cat(parts, -1)


def command_onehot(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per arm slot (left, right): object one-hot (6), basket one-hot (3), active bit (1): 20 (inactive: all zero)."""
    cmd = command(env)
    parts = []
    for s in range(N_SLOT):
        act = (cmd[:, s, 2:3] == 1).float()
        parts += [torch.nn.functional.one_hot(cmd[:, s, 0], N_OBJ).float() * act,
                  torch.nn.functional.one_hot(cmd[:, s, 1], N_BASKET).float() * act, act]
    return torch.cat(parts, -1)


def progress_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    return progress(env).flags.float()


# ---------------------------------------------------------------- rewards (sparse: one-time milestones + success)


class milestones(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.paid = torch.zeros((self.num_envs, len(FLAGS)), dtype=torch.bool, device=self.device)
        w = list(MILESTONE_W[:5]) * N_SLOT + [MILESTONE_W[5]]
        self.w = torch.tensor(w, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.paid[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        flags = progress(env).flags
        reward = ((flags & ~self.paid).float() * self.w).sum(-1)
        self.paid = flags.clone()
        return reward


class tilt_penalty(ManagerTermBase):
    """1 on the step an active slot's vessel has rested tipped (> TILT_PEN_TH) in a basket for TILT_PEN_STEPS steps; at
    most once per slot and episode (weight -TILT_PEN). Not dense: nothing to farm, and it can only lower the return of
    episodes that end with a tipped vessel (which never succeed: success needs tilt < TILT_MAX)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.paid = torch.zeros((self.num_envs, N_SLOT), dtype=torch.bool, device=self.device)
        self.count = torch.zeros((self.num_envs, N_SLOT), dtype=torch.long, device=self.device)
        self.total = 0

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.paid[ids] = False
        self.count[ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        pos = objs_pos(env)
        vel = objs_vel(env)
        started = env.episode_length_buf >= SETTLE_STEPS
        out = torch.zeros(self.num_envs, device=self.device)
        for s in range(N_SLOT):
            p = slot_pos(env, s, pos)
            speed = torch.linalg.vector_norm(_pick(vel, slot_obj(env, s)), dim=-1)
            bad = (slot_active(env, s) & started & (tilt(slot_quat(env, s)) > TILT_PEN_TH) & in_baskets(env, p).any(-1)
                   & (speed < 0.05))
            self.count[:, s] = torch.where(bad, self.count[:, s] + 1, 0)
            fire = (self.count[:, s] >= TILT_PEN_STEPS) & ~self.paid[:, s]
            self.paid[:, s] |= fire
            out += fire.float()
        return out


DISTURB_PEN = _f("BITIDY_CB_DISTURB_PEN", 0.0)
"""> 0: potential-based penalty on the displacement of vessels the policy must not move (not commanded, not a member of
a target stack): Phi = sum over them of clamp(d - DISTURB_TOL, 0, DISTURB_CAP), reward = -(Phi_t - Phi_{t-1}) with
weight DISTURB_PEN per metre. Telescopes to -DISTURB_PEN * Phi_final per episode (nothing to farm) but is paid on the
step of the bump, from 3 mm on, long before other_moved (OTHER_TOL) fires. 0 (default): no reward term."""
DISTURB_TOL = _f("BITIDY_CB_DISTURB_TOL", 0.003)
DISTURB_CAP = _f("BITIDY_CB_DISTURB_CAP", 0.03)
WALL_PEN = _f("BITIDY_CB_WALL_PEN", 0.0)
"""> 0: per-step penalty while a held vessel is lowered into its target basket (inside the footprint, below rim +
5 cm): clamp(WALL_CLR - rim-to-inner-wall clearance, 0) metres, weight WALL_PEN. Tipping is concentrated at clearance
< 5 mm (rim catches the wall). 0 (default): no reward term."""
WALL_CLR = _f("BITIDY_CB_WALL_CLR", 0.008)


HTILT_PEN = _f("BITIDY_CB_HTILT_PEN", 0.0)
"""> 0: per-step penalty while a slot's vessel is held: clamp(tilt - HTILT_TOL, 0) rad, weight HTILT_PEN. A rim pinch
lets the vessel hang tilted (hinge): a swinging, low-hanging vessel bumps neighbours and catches the basket wall."""
HTILT_TOL = _f("BITIDY_CB_HTILT_TOL", 0.2)
LOW_PEN = _f("BITIDY_CB_LOW_PEN", 0.0)
"""> 0: per-step penalty on the horizontal speed (beyond LOW_VTOL m/s) of a held vessel that is still within LOW_H of its
start height and not over its target basket: lift first, then traverse. Weight LOW_PEN per m/s."""
LOW_H = _f("BITIDY_CB_LOW_H", 0.06)
LOW_VTOL = _f("BITIDY_CB_LOW_VTOL", 0.03)


def held_tilt_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    out = torch.zeros(env.num_envs, device=env.device)
    for s in range(N_SLOT):
        ex = (tilt(slot_quat(env, s)) - HTILT_TOL).clamp(0.0, 1.5)
        out += torch.where(held(env, s), torch.nan_to_num(ex), torch.zeros_like(out))
    return out  # weight -HTILT_PEN


def low_traverse_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos, vel, st = objs_pos(env), objs_vel(env), _state(env)
    out = torch.zeros(env.num_envs, device=env.device)
    for s in range(N_SLOT):
        p = slot_pos(env, s, pos)
        low = p[:, 2] < _pick(st["ref"], slot_obj(env, s))[:, 2] + LOW_H
        over_tgt = _pick(in_baskets(env, p, margin=0.02, z_above=0.3), command(env)[:, s, 1])
        v = torch.linalg.vector_norm(_pick(vel, slot_obj(env, s))[:, :2], dim=-1)
        bad = held(env, s) & low & ~over_tgt
        out += torch.where(bad, torch.nan_to_num(v - LOW_VTOL).clamp(0.0, 1.0), torch.zeros_like(out))
    return out  # weight -LOW_PEN


class disturb_penalty(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.prev = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self.prev[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        st = _state(env)
        started = env.episode_length_buf >= SETTLE_STEPS
        d = torch.linalg.vector_norm(objs_pos(env) - st["ref"], dim=-1)
        free = ~commanded(env) & ~stack_members(env, 0) & ~stack_members(env, 1)
        phi = ((d - DISTURB_TOL).clamp(0.0, DISTURB_CAP) * free.float()).sum(-1)
        phi = torch.where(started, torch.nan_to_num(phi), torch.zeros_like(phi))
        out = phi - self.prev  # weight is -DISTURB_PEN
        self.prev = phi
        return out


def wall_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos = objs_pos(env)
    g = _geo_t(env.device)
    out = torch.zeros(env.num_envs, device=env.device)
    for s in range(N_SLOT):
        p = slot_pos(env, s, pos)
        in_cmd = _pick(in_baskets(env, p, margin=0.0, z_above=0.05), command(env)[:, s, 1])
        clr = _clearance(slot_basket(env, s), p[:, :2], g["r_top"][slot_type(env, s)])
        bad = held(env, s) & in_cmd
        out += torch.where(bad, (WALL_CLR - torch.nan_to_num(clr)).clamp(0.0, 0.05), torch.zeros_like(out))
    return out  # weight is -WALL_PEN


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    return progress(env).success.float()


# ---------------------------------------------------------------- terminations / stats


_TCLEAR_BINS = (0.005, 0.01, 0.015, 0.02)


def _diag_class(fl: list, ok: bool, d: dict, depth: int) -> str:
    """Failure class of one active slot at the end of its first episode."""
    grasp = fl[0]
    if ok:
        return "ok"
    if not grasp:
        return "never_grasped"
    if d["tilt"] > TILT_MAX and d["in_any"] > 0.5:
        return "tipped"
    if d["held"] > 0.5:
        return "held_timeout"
    if d["placed_ok"] > 0.5:
        return "not_released"
    if d["in_cmd"] > 0.5:
        return "not_nested" if depth > 0 else "off_zone"
    if d["in_any"] > 0.5:
        return "wrong_basket"
    return "dropped"


GEO_LOG = os.environ.get("BITIDY_CB_GEO", "")
"""BITIDY_CB_GEO=<file.jsonl> (11/21): one JSON line per first episode with the placement (arm base offsets incl. lift,
baskets, commanded vessels' start xy), the per-arm stage flags, slot success and (with BITIDY_CB_DIAG) failure class -
to relate oracle failures to where the arms / baskets / vessels were (sim/vla/geo_report.py)."""


def _geo_dump(env, first: torch.Tensor, p: "CupBasketProgress") -> None:
    import json

    st = _state(env)
    c = p.cmd[first].cpu().tolist()
    fl = p.flags[first].cpu().tolist()
    oks = p.slot_ok[first].cpu().tolist()
    succ = p.success[first].cpu().tolist()
    off = st["prev_base_off"][first].cpu().tolist()
    dz = st["prev_base_dz"][first].cpu().tolist()
    bk = st["prev_basket"][first].cpu().tolist()
    ref = st["prev_ref"][first].cpu().tolist()
    dep = st["prev_depth"][first].clamp(max=2).cpu().tolist()
    dg = p.diag[first].cpu().tolist() if DIAG else None
    with open(GEO_LOG, "a") as fh:
        for e in range(len(c)):
            arms = []
            for s in range(N_SLOT):
                bx, by = BASES[s][0] + off[e][3 * s], BASES[s][1] + off[e][3 * s + 1]
                a = {"base": [round(bx, 4), round(by, 4), round(off[e][3 * s + 2], 4), round(dz[e][s], 4)],
                     "off": [round(off[e][3 * s], 4), round(off[e][3 * s + 1], 4)], "active": c[e][s][2] == 1}
                if a["active"]:
                    o, b = c[e][s][0], c[e][s][1]
                    ox, oy = ref[e][o][0], ref[e][o][1]
                    a.update(obj=o, basket=b, obj_xy=[round(ox, 4), round(oy, 4)], depth=dep[e][s],
                             flags=fl[e][5 * s: 5 * s + 5], ok=bool(oks[e][s]),
                             d_obj=round(math.hypot(ox - bx, oy - by), 4),
                             d_bk=round(math.hypot(bk[e][b][0] - bx, bk[e][b][1] - by), 4),
                             d_obj_bk=round(math.hypot(bk[e][b][0] - ox, bk[e][b][1] - oy), 4))
                    if dg is not None:
                        a["cls"] = _diag_class(fl[e][5 * s: 5 * s + 5], bool(oks[e][s]), dict(zip(DIAG_KEYS, dg[e][s])),
                                               dep[e][s])
                arms.append(a)
            fh.write(json.dumps({"ok": bool(succ[e]), "other_moved": bool(fl[e][-1]), "arms": arms,
                                 "baskets": [[round(v, 4) for v in b] for b in bk[e]]}) + "\n")


def _diag_account(env, first: torch.Tensor, p: "CupBasketProgress") -> None:
    """BITIDY_CB_DIAG: classify every active slot of the first episodes; print one cumulative JSON line."""
    import json

    st = _state(env)
    D = st.setdefault("diag", {"episodes": 0, "joint_fail": 0, "ep_other_moved": 0, "ep_other_moved_fail": 0,
                               "slots": 0, "cls": {}, "cls_type": [{}, {}], "cls_depth": [{}, {}, {}],
                               "tipped_type_depth": [[0, 0, 0], [0, 0, 0]], "slots_type_depth": [[0, 0, 0], [0, 0, 0]],
                               "tipped_after_placed": 0, "ok_slot_in_failed_ep": 0, "single_pair_fail": [0, 0],
                               "tclear_bins": list(_TCLEAR_BINS), "tclear_all": [[0] * 5, [0] * 5],
                               "tclear_tipped": [[0] * 5, [0] * 5], "tipped_final_clear_sum": 0.0})
    c = p.cmd[first].cpu().tolist()
    f = p.diag[first].cpu().tolist()
    fl = p.flags[first].cpu().tolist()
    oks = p.slot_ok[first].cpu().tolist()
    succ = p.success[first].cpu().tolist()
    dep = st.get("prev_depth", st["depth"])[first].clamp(max=2).cpu().tolist()
    l2 = hasattr(p, "l2_ng")
    if l2:
        ng, ht, rl = p.l2_ng[first].cpu().tolist(), p.l2_ht[first].cpu().tolist(), p.l2_rel[first].cpu().tolist()
        L = D.setdefault("l2", {})
    for e in range(len(c)):
        D["episodes"] += 1
        D["joint_fail"] += int(not succ[e])
        D["ep_other_moved"] += int(fl[e][-1])
        D["ep_other_moved_fail"] += int(fl[e][-1] and not succ[e])
        nact = sum(1 for s in range(N_SLOT) if c[e][s][2] == 1)
        if not succ[e]:
            D["single_pair_fail"][0 if nact == 1 else 1] += 1
        for s in range(N_SLOT):
            if c[e][s][2] != 1:
                continue
            d = dict(zip(DIAG_KEYS, f[e][s]))
            typ, depth = OBJ_TYPE[c[e][s][0]], dep[e][s]
            k = _diag_class(fl[e][5 * s: 5 * s + 5], bool(oks[e][s]), d, depth)
            D["slots"] += 1
            for tab in (D["cls"], D["cls_type"][typ], D["cls_depth"][depth]):
                tab[k] = tab.get(k, 0) + 1
            D["slots_type_depth"][typ][depth] += 1
            b = sum(1 for t in _TCLEAR_BINS if d["tclear"] >= t)
            D["tclear_all"][typ][b] += 1
            if k == "ok" and not succ[e]:
                D["ok_slot_in_failed_ep"] += 1
            if k == "tipped":
                D["tipped_type_depth"][typ][depth] += 1
                D["tclear_tipped"][typ][b] += 1
                D["tipped_after_placed"] += int(fl[e][5 * s + 3])
                D["tipped_final_clear_sum"] += d["clear"]
            if l2:  # per class: grasp attempts, carry tilt, first-release state (BITIDY_CB_LOG2)
                q = L.setdefault(k, {"n": 0, "mind": [0, 0, 0, 0], "push2cm": 0, "air_any": 0, "air_sum": 0,
                                     "htilt": [0, 0, 0, 0], "rel_n": 0, "rel_tilt": [0, 0, 0, 0], "rel_dz": [0, 0, 0, 0],
                                     "rel_dxy": [0, 0, 0, 0], "rel_clr5mm": 0, "rel_in": 0})
                m, pu, air = ng[e][s]
                q["n"] += 1
                q["mind"][sum(1 for t in (0.01, 0.02, 0.04) if m >= t)] += 1
                q["push2cm"] += int(pu > 0.02)
                q["air_any"] += int(air > 0)
                q["air_sum"] += int(air)
                q["htilt"][sum(1 for t in (0.2, 0.4, 0.7) if ht[e][s] >= t)] += 1
                r = rl[e][s]
                if r[0] >= 0:
                    q["rel_n"] += 1
                    q["rel_tilt"][sum(1 for t in (0.1, 0.2, 0.4) if r[0] >= t)] += 1
                    q["rel_dz"][sum(1 for t in (0.01, 0.025, 0.05) if r[2] >= t)] += 1
                    q["rel_dxy"][sum(1 for t in (0.005, 0.01, 0.02) if r[1] >= t)] += 1
                    q["rel_clr5mm"] += int(r[3] < 0.005)
                    q["rel_in"] += int(r[4] > 0.5)
    print("BITIDY_CB_DIAG=" + json.dumps(D), flush=True)


def _rate(t: torch.Tensor) -> list:
    t = t.cpu()
    return [round(float(r[1]) / max(int(r[0]), 1), 3) for r in t]


class cup_basket_success(ManagerTermBase):
    """Latches each episode's flags into ``env._bi_final`` (last column = joint success) and prints first-episode success:
    joint (all / single / pair instructions), per arm, per basket, per type, per stack depth, funnel
    (``BITIDY_CB_STATS``). Per-pair numbers count each active slot (latched per-arm success)."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        progress(env)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        env = self._env
        ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None or isinstance(env_ids, slice)
               else torch.as_tensor(env_ids, device=env.device))
        p = progress(env)
        env._bi_final[ids] = torch.cat((p.flags[ids], p.success[ids].unsqueeze(-1)), dim=-1)
        st = _state(env)
        first = ids[~st["seen"][ids] & (env.episode_length_buf[ids] > 0)]
        if len(first):
            st["seen"][first] = True
            c = p.cmd[first]
            ok = p.success[first].long()
            one = torch.ones_like(ok)
            nact = (c[:, :, 2] == 1).sum(-1).clamp(1, 2)
            for idx in (torch.zeros_like(nact), nact):
                st["s_joint"][..., 0].index_put_((idx,), one, accumulate=True)
                st["s_joint"][..., 1].index_put_((idx,), ok, accumulate=True)
            for s in range(N_SLOT):
                act = c[:, s, 2] == 1
                if not bool(act.any()):
                    continue
                cs, so = c[act, s], p.slot_ok[first][act, s].long()
                o1 = torch.ones_like(so)
                typ = obj_type(env.device)[cs[:, 0]]
                d = st.get("prev_depth", st["depth"])[first][act, s].clamp(max=2)
                arm = torch.full_like(so, s)
                for key, idx in (("s_arm", (arm,)), ("s_basket", (cs[:, 1],)), ("s_type", (typ,)), ("s_depth", (d,)),
                                 ("s_type_depth", (typ, d))):
                    st[key][..., 0].index_put_(idx, o1, accumulate=True)
                    st[key][..., 1].index_put_(idx, so, accumulate=True)
            if DIAG:
                _diag_account(env, first, p)
            if GEO_LOG:
                _geo_dump(env, first, p)
            st["funnel"] += torch.cat((one.sum().view(1), env._bi_final[first].long().sum(0)))
            fu = st["funnel"].cpu()
            funnel = {k: round(float(fu[1 + q]) / max(int(fu[0]), 1), 3) for q, k in enumerate(list(FLAGS) + ["success"])}
            sj = st["s_joint"].cpu()
            print(f"BITIDY_CB_STATS n={int(sj[0, 0])} joint={_rate(sj)[0]} joint_single={_rate(sj)[1]} "
                  f"joint_pair={_rate(sj)[2]} n_single_pair={sj[1:, 0].tolist()} per_arm(L,R)={_rate(st['s_arm'])} "
                  f"n_arm={st['s_arm'][:, 0].tolist()} per_basket={_rate(st['s_basket'])} per_type(cup,bowl)={_rate(st['s_type'])} "
                  f"per_depth(0,1,2)={_rate(st['s_depth'])} n_depth={st['s_depth'][:, 0].tolist()} "
                  f"type_x_depth={[_rate(t) for t in st['s_type_depth']]} funnel={funnel} "
                  f"fallback={st['fallback']}/{st['sampled']} swapped={st['swapped']}", flush=True)
        p.reset(ids)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        p = progress(env)
        p.update(env)
        if os.environ.get("BITIDY_NO_SUCCESS_END"):
            return torch.zeros_like(p.success)
        return p.success.clone()


def dropped(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (objs_pos(env)[..., 2] < TABLE_TOP - 0.05).any(-1)


# ---------------------------------------------------------------- scene


@clone
def _spawn_vessel(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Tapered cup / bowl as one rigid body: ``nseg`` tilted box wall segments (polygon ring) and two crossed square
    floor plates; origin at the bottom centre."""
    from pxr import Gf, UsdGeom, UsdPhysics

    g = GEO[cfg.kind]
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(g["mass"])
    a, t, h, nseg = g["alpha"], g["t"], g["h"], g["nseg"]
    length = h / math.cos(a)
    rc = 0.5 * (g["r_top"] + g["r_bot"]) - 0.5 * t / math.cos(a)
    width = 2 * g["r_top"] * math.tan(math.pi / nseg) + 0.0005
    parts = []
    for i in range(nseg):
        th = 2 * math.pi * i / nseg
        parts.append((f"w{i}", (rc * math.cos(th), rc * math.sin(th), g["z0"] + h / 2), math.degrees(th), math.degrees(a),
                      (t, width, length)))
    side = math.sqrt(2) * (g["r_bot"] - 0.001)
    for i, rz in enumerate((0.0, 45.0)):
        parts.append((f"floor{i}", (0.0, 0.0, g["floor"] / 2), rz, 0.0, (side, side, g["floor"])))
    for name, pos, rz, ry, size in parts:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/{name}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xform.AddRotateZOp().Set(rz)
        xform.AddRotateYOp().Set(ry)
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*cfg.color)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    _bind_workshop_contact_material(prim, prim_path)
    if PAINT_MAT:  # runtime-writable colour (wx_env redraws it per episode)
        mat = f"{prim_path}/Looks/paint"
        sim_utils.spawn_preview_surface(mat, sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cfg.color), roughness=0.6))
        sim_utils.bind_visual_material(prim_path, mat, stage=stage)
    return prim


@clone
def _spawn_basket(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Open basket (4 low walls + floor) as one kinematic rigid body floating 1 mm over the desk; origin at the bottom
    centre, length along local x."""
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.3)
    hu, hv, wz = IN_L / 2 + B_WALL / 2, IN_W / 2 + B_WALL / 2, (B_WALL_H + WALL_GAP) / 2
    parts = (("front", (hu, 0.0, wz), (B_WALL, IN_W + 2 * B_WALL, B_WALL_H - WALL_GAP)),
             ("back", (-hu, 0.0, wz), (B_WALL, IN_W + 2 * B_WALL, B_WALL_H - WALL_GAP)),
             ("left", (0.0, hv, wz), (IN_L, B_WALL, B_WALL_H - WALL_GAP)),
             ("right", (0.0, -hv, wz), (IN_L, B_WALL, B_WALL_H - WALL_GAP)),
             ("floor", (0.0, 0.0, WALL_GAP + B_FLOOR / 2), (IN_L, IN_W, B_FLOOR)))
    for name, pos, size in parts:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/{name}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        shade = 0.8 if name == "floor" else 1.0
        cube.CreateDisplayColorAttr([Gf.Vec3f(*(shade * c for c in cfg.color))])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    _bind_workshop_contact_material(prim, prim_path)
    if PAINT_MAT:  # runtime-writable colour (wx_env redraws it per episode)
        mat = f"{prim_path}/Looks/paint"
        sim_utils.spawn_preview_surface(mat, sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cfg.color), roughness=0.6))
        sim_utils.bind_visual_material(prim_path, mat, stage=stage)
    return prim


def _spawn_rack(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Self-stacking cup rack (cad/cup_rack/cup_rack.stl, BITIDY_CB_RACK) as one kinematic body of boxes: base plate,
    C-shaped bore wall (front opening +-80 deg about local +x, up to 104 mm), closed throat ring (104-114), 36-segment
    funnel (53 -> 96 mm, 114-144), and (RACK_SLEEVE) the TPU side sleeve closing the front opening. Origin: bore axis on
    the desk."""
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.2)
    g0, r0, t = WALL_GAP, RACK_BORE_R, RACK_WALL
    parts = [("plate", (-0.010, 0.0, g0 + 0.002), (0.110, 0.100, 0.004), 0.0, 0.0)]
    rc = r0 + t / 2
    w = 2 * rc * math.tan(math.radians(5.0)) * 1.2
    for k in range(20):  # C wall, 10 deg segments from 80 to 280 deg
        th = 85.0 + 10.0 * k
        parts.append((f"wall{k}", (rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th)), g0 + 0.054),
                      (t, w, 0.100), th, 0.0))
    phi = math.atan2(0.0215, 0.030)
    ft = 0.003
    rm, zm = 0.03725 + 0.5 * ft * math.cos(phi), 0.129 - 0.5 * ft * math.sin(phi)
    wf = 2 * 0.0425 * math.tan(math.radians(5.0)) * 1.2
    for k in range(36):
        th = 5.0 + 10.0 * k
        parts.append((f"throat{k}", (rc * math.cos(math.radians(th)), rc * math.sin(math.radians(th)), g0 + 0.109),
                      (t, w, 0.010), th, 0.0))
        parts.append((f"funnel{k}", (rm * math.cos(math.radians(th)), rm * math.sin(math.radians(th)), g0 + zm),
                      (ft, wf, math.hypot(0.0215, 0.030) + 0.002), th, math.degrees(phi)))
    if RACK_SLEEVE:  # TPU side sleeve: 24 x 10 deg segments, -120..120 deg about local +x, r 30.7..33.9 mm, z 4..104
        rs, ts = 0.0323, 0.0032
        ws = 2 * rs * math.tan(math.radians(5.0)) * 1.2
        UsdGeom.Xform.Define(stage, f"{prim_path}/Sleeve")
        for k in range(24):
            th = -115.0 + 10.0 * k
            parts.append((f"Sleeve/seg{k}", (rs * math.cos(math.radians(th)), rs * math.sin(math.radians(th)), g0 + 0.054),
                          (ts, ws, 0.100), th, 0.0))
    for name, pos, size, rz, ry in parts:
        cube = UsdGeom.Cube.Define(stage, f"{prim_path}/{name}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xform.AddRotateZOp().Set(float(rz))
        xform.AddRotateYOp().Set(float(ry))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*(RACK_SLEEVE_COLOR if name.startswith("Sleeve/") else cfg.color))])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    _bind_workshop_contact_material(prim, prim_path)
    if PAINT_MAT:
        mat = f"{prim_path}/Looks/paint"
        sim_utils.spawn_preview_surface(mat, sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(cfg.color), roughness=0.6))
        sim_utils.bind_visual_material(prim_path, mat, stage=stage)
        if RACK_SLEEVE:  # the sleeve's own (TPU) colour: the closer binding wins
            smat = f"{prim_path}/Looks/sleeve"
            sim_utils.spawn_preview_surface(smat, sim_utils.PreviewSurfaceCfg(diffuse_color=RACK_SLEEVE_COLOR, roughness=0.8))
            sim_utils.bind_visual_material(f"{prim_path}/Sleeve", smat, stage=stage)
    return prim


def _slide_usd(part: str, mirror: bool = False) -> str:
    """Path of a small usda next to slide_v10(_mirror).usda that references only /Slide/<part> (Fixed or Carriage)."""
    base_name = "slide_v10_mirror" if mirror else "slide_v10"
    src = os.path.abspath(os.path.join(SLIDE_DIR, base_name + ".usda"))
    if not os.path.exists(src):
        raise FileNotFoundError(f"BITIDY_CB_SLIDE=1 needs {src} (set WX_SLIDE_DIR; build with cad/slide/make_slide_usd.py)")
    path = os.path.join(os.path.dirname(src), f"{base_name}_{part.lower()}.usda")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'#usda 1.0\n(\n    defaultPrim = "{part}"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
                f'def Xform "{part}" (\n    prepend references = @./{base_name}.usda@</Slide/{part}>\n)\n{{\n}}\n')
    return path


def _spawn_slide_stage(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Fixed part of the V10 slide stage (BITIDY_CB_SLIDE) as one kinematic body: the visual meshes (robot frame at q = 0)
    plus one hidden collider box on the 2020 extrusion (bottom 38 mm over the desk; nothing reaches it)."""
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(2.0)
    vis = stage.DefinePrim(f"{prim_path}/Visual", "Xform")
    vis.GetReferences().AddReference(cfg.usd_path)
    box = UsdGeom.Cube.Define(stage, f"{prim_path}/Bar2020")
    box.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(box)
    bx = 0.0444 - 0.0622 if cfg.mirror else 0.0622
    x.AddTranslateOp().Set(Gf.Vec3d(bx, 0.0326, -0.0259))  # 2020 x 600: x_s -340..260, y_s +-10, z_s -4..16
    x.AddScaleOp().Set(Gf.Vec3f(0.600, 0.020, 0.020))
    box.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    return prim


@configclass
class SlideSpawnCfg(sim_utils.SpawnerCfg):
    func = _spawn_slide_stage
    usd_path: str = ""
    mirror: bool = False


def _slide_stage(name: str, x: float, y: float, yaw: float, mirror: bool = False) -> RigidObjectCfg:
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Slide_{name}",
                          spawn=SlideSpawnCfg(usd_path=_slide_usd("Fixed", mirror), mirror=mirror),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, SLIDE_DZ),
                                                                    rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))))


def _slide_carriage(name: str, mirror: bool = False):
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}/base/SlideCarriage",
                        spawn=sim_utils.UsdFileCfg(usd_path=_slide_usd("Carriage", mirror)))


_SO101_SPAWN = base.SO101_CFG.spawn.func


def _spawn_so101_slide(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """BITIDY_CB_SLIDE_JOINT: the workshop SO-101, then a ``slide_anchor`` body takes the fixed root joint and the base
    link hangs on it by a prismatic joint ``joints/slide`` along the robot x axis (= the stage travel)."""
    from pxr import Gf, UsdGeom, UsdPhysics

    prim = _SO101_SPAWN(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = prim.GetStage()
    anchor = UsdGeom.Xform.Define(stage, f"{prim_path}/slide_anchor").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(anchor)
    mass = UsdPhysics.MassAPI.Apply(anchor)
    mass.CreateMassAttr(0.3)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-3, 1e-3, 1e-3))
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    root = UsdPhysics.Joint(stage.GetPrimAtPath(f"{prim_path}/root_joint"))
    root.GetBody1Rel().SetTargets([anchor.GetPath()])
    j = UsdPhysics.PrismaticJoint.Define(stage, f"{prim_path}/joints/slide")
    j.CreateAxisAttr("X")
    j.CreateBody0Rel().SetTargets([anchor.GetPath()])
    j.CreateBody1Rel().SetTargets([stage.GetPrimAtPath(f"{prim_path}/base").GetPath()])
    for a in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
        a(Gf.Vec3f(0.0, 0.0, 0.0))
    for a in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
        a(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLowerLimitAttr(-SLIDE_MAX - 0.004)
    j.CreateUpperLimitAttr(SLIDE_MAX + 0.004)
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(SLIDE_KP)
    drive.CreateDampingAttr(SLIDE_KD)
    drive.CreateMaxForceAttr(SLIDE_FMAX)
    drive.CreateTargetPositionAttr(0.0)
    return prim


def _slide_joint_arm(cfg):
    """Robot cfg with the prismatic slide (spawn wrapper + its own implicit actuator + q0 = 0)."""
    from isaaclab.actuators import ImplicitActuatorCfg

    act = dict(cfg.actuators)
    act["slide"] = ImplicitActuatorCfg(joint_names_expr=["slide"], stiffness=SLIDE_KP, damping=SLIDE_KD,
                                       effort_limit_sim=SLIDE_FMAX, velocity_limit_sim=1.0)
    jp = dict(cfg.init_state.joint_pos)
    jp["slide"] = 0.0
    return cfg.replace(spawn=cfg.spawn.replace(func=_spawn_so101_slide), actuators=act,
                       init_state=cfg.init_state.replace(joint_pos=jp))


@configclass
class RackSpawnCfg(sim_utils.SpawnerCfg):
    func = _spawn_rack
    color: tuple[float, float, float] = (0.55, 0.55, 0.55)


def _rack() -> RigidObjectCfg:
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Rack", spawn=RackSpawnCfg(color=RACK_COLOR),
                          init_state=RigidObjectCfg.InitialStateCfg(
                              pos=(RACK_XY[0], RACK_XY[1], TABLE_TOP),
                              rot=(0.0, 0.0, math.sin(RACK_YAW / 2), math.cos(RACK_YAW / 2))))


@configclass
class VesselSpawnCfg(sim_utils.SpawnerCfg):
    func = _spawn_vessel
    kind: int = 0
    color: tuple[float, float, float] = (0.9, 0.1, 0.1)


@configclass
class BasketSpawnCfg(sim_utils.SpawnerCfg):
    func = _spawn_basket
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)


_DEFAULT_BASKETS = ((ROW_X, -ROW_PITCH), (ROW_X, 0.0), (ROW_X, ROW_PITCH))


def _basket(j: int) -> RigidObjectCfg:
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Basket{j}", spawn=BasketSpawnCfg(color=BASKET_COLORS[j]),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(*_DEFAULT_BASKETS[j], TABLE_TOP)))


def _obj(i: int) -> RigidObjectCfg:
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obj{i}", spawn=VesselSpawnCfg(kind=OBJ_TYPE[i], color=OBJ_COLORS[i]),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(*FIXED_SLOTS[i], TABLE_TOP)))


@configclass
class CupBasketSceneCfg(base.BiSceneCfg):
    robot_left = base._arm("robot_left", 0.0, x=LEFT_BASE[0])
    robot_right = base._arm("robot_right", 0.0, x=FACING_X, facing_back=True)
    if SLIDE:  # roots on the slide stages (the reset event writes the same height)
        robot_left = robot_left.replace(init_state=robot_left.init_state.replace(pos=(LEFT_BASE[0], 0.0, SLIDE_DZ)))
        robot_right = robot_right.replace(init_state=robot_right.init_state.replace(pos=(*RIGHT_BASE, SLIDE_DZ)))
    if SLIDE_JOINT:
        robot_left = _slide_joint_arm(robot_left)
        robot_right = _slide_joint_arm(robot_right)
    cube = None
    target_pad = None
    right_fixed_jaw_cube = None
    right_moving_jaw_cube = None
    basket0 = _basket(0)
    basket1 = _basket(1)
    basket2 = _basket(2)
    obj0 = _obj(0)
    obj1 = _obj(1)
    obj2 = _obj(2)
    obj3 = _obj(3)
    obj4 = _obj(4)
    obj5 = _obj(5)
    rack = _rack() if RACK else None
    if SLIDE:  # V10 slide stages (fixed part posed per episode) + carriages under the base links
        slide_robot_left = _slide_stage("robot_left", LEFT_BASE[0], LEFT_BASE[1], _ARM_YAW0["robot_left"])
        slide_robot_right = _slide_stage("robot_right", RIGHT_BASE[0], RIGHT_BASE[1], _ARM_YAW0["robot_right"], SLIDE_MIRROR)
        slide_carriage_left = _slide_carriage("robot_left")
        slide_carriage_right = _slide_carriage("robot_right", SLIDE_MIRROR)


# ---------------------------------------------------------------- config

OPEN_DEG = _f("BITIDY_CB_OPEN_DEG", 0)
"""> 0: both grippers open only this far (deg) instead of the full 14.6 deg."""


@configclass
class CupBasketActionsCfg:
    left_arm, left_gripper = base._arm_actions("robot_left")
    right_arm, right_gripper = base._arm_actions("robot_right")
    if OPEN_DEG > 0:
        left_gripper = left_gripper.replace(open_command_expr={"gripper": math.radians(OPEN_DEG)})
        right_gripper = right_gripper.replace(open_command_expr={"gripper": math.radians(OPEN_DEG)})
    if servo.ON:
        # BITIDY_CB_SERVO=1: STS3215 servo model on the goal side (servo.py); action dims and semantics unchanged
        left_arm = left_arm.replace(class_type=servo.ServoRelativeJointPositionAction)
        right_arm = right_arm.replace(class_type=servo.ServoRelativeJointPositionAction)
        left_gripper = left_gripper.replace(class_type=servo.ServoBinaryJointPositionAction)
        right_gripper = right_gripper.replace(class_type=servo.ServoBinaryJointPositionAction)


@configclass
class CupBasketCriticCfg(base.PolicyCfg):
    """Privileged (noise-free): joints etc. (base PolicyCfg), scene 54, per-arm relative 18, per-arm command 20, flags 11,
    base offsets 6."""

    cube = ObsTerm(func=scene_state)
    relative = ObsTerm(func=target_relative)
    command = ObsTerm(func=command_onehot)
    progress = ObsTerm(func=progress_flags)
    base = ObsTerm(func=base_offsets)
    if servo.ON:
        # joint_target = the written servo goal, as the real robot reports it
        left_joint_target = ObsTerm(func=servo.servo_joint_target,
                                    params={"asset_cfg": SceneEntityCfg("robot_left", joint_names=_JOINTS)})
        right_joint_target = ObsTerm(func=servo.servo_joint_target,
                                     params={"asset_cfg": SceneEntityCfg("robot_right", joint_names=_JOINTS)})


@configclass
class CupBasketPolicyCfg(CupBasketCriticCfg):
    """Same terms with pose-estimation noise on the vessel / basket poses."""

    cube = ObsTerm(func=scene_state, params={"noisy": True})
    relative = ObsTerm(func=target_relative, params={"noisy": True})


@configclass
class CupBasketObservationsCfg:
    policy: CupBasketCriticCfg = CupBasketPolicyCfg()
    critic: CupBasketCriticCfg = CupBasketCriticCfg()


PHYS_PARTS = [p for p in os.environ.get("BITIDY_CB_PHYS", "").split(",") if p]
"""BITIDY_CB_PHYS=gains,joints,mass,mat: physics randomization on reset (default off = no randomization). Same terms as
wrist_student/wx_env.py. BITIDY_CB_PHYS_GAIN=<half width> (default 0.3 -> stiffness/damping x[0.7,1.3]) for a curriculum;
BITIDY_CB_PHYS_JF=lo,hi joint friction scale (default 0.6,2.0); BITIDY_CB_PHYS_ARM=lo,hi armature scale (0.8,1.3)."""


def _phys_events() -> dict:
    from isaaclab.envs import mdp as imdp
    from isaaclab.managers import SceneEntityCfg

    g = _f("BITIDY_CB_PHYS_GAIN", 0.3)
    gr = (1.0 - g, 1.0 + g)
    jf, ja = _pair("BITIDY_CB_PHYS_JF", "0.6,2.0"), _pair("BITIDY_CB_PHYS_ARM", "0.8,1.3")
    arm_j = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    ev = {}
    for arm in ARMS:
        if "gains" in PHYS_PARTS:
            for key, joints in (("gains", arm_j), ("grip_gains", ["gripper"])):
                ev[f"{arm}_{key}"] = EventTerm(func=imdp.randomize_actuator_gains, mode="reset", params={
                    "asset_cfg": SceneEntityCfg(arm, joint_names=joints), "stiffness_distribution_params": gr,
                    "damping_distribution_params": gr, "operation": "scale", "distribution": "uniform"})
        if "joints" in PHYS_PARTS:
            ev[f"{arm}_joints"] = EventTerm(func=imdp.randomize_joint_parameters, mode="reset", params={
                "asset_cfg": SceneEntityCfg(arm, joint_names=arm_j + ["gripper"]), "friction_distribution_params": jf,
                "armature_distribution_params": ja, "operation": "scale", "distribution": "uniform"})
    for i in range(N_OBJ):
        if "mass" in PHYS_PARTS:
            ev[f"obj{i}_mass"] = EventTerm(func=imdp.randomize_rigid_body_mass, mode="reset", params={
                "asset_cfg": SceneEntityCfg(f"obj{i}"), "mass_distribution_params": (0.7, 1.3), "operation": "scale"})
        if "mat" in PHYS_PARTS:
            ev[f"obj{i}_mat"] = EventTerm(func=imdp.randomize_rigid_body_material, mode="reset", params={
                "asset_cfg": SceneEntityCfg(f"obj{i}"), "static_friction_range": (0.3, 0.9),
                "dynamic_friction_range": (0.3, 0.9), "restitution_range": (0.0, 0.02), "num_buckets": 64})
    return ev


def _set_effort_limit(env, env_ids, asset_cfg, limit: float):
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    n = len(ids) if not isinstance(ids, slice) else asset.num_joints
    asset.write_joint_effort_limit_to_sim_index(limits=torch.full((env.num_envs, n), limit, device=env.device),
                                                joint_ids=ids)


def _servo_events() -> dict:
    """BITIDY_CB_SERVO=1: per-episode STS3215 PD / joint parameters in absolute units (measured ranges, servo.py).
    BITIDY_CB_SERVO_KP (log-uniform), _KD, _ARMATURE, _FRICTION ranges; _EFFORT arm, _EFFORT_G gripper (N m)."""
    from isaaclab.envs import mdp as imdp
    from isaaclab.managers import SceneEntityCfg

    kp, kd = _pair("BITIDY_CB_SERVO_KP", "16,62"), _pair("BITIDY_CB_SERVO_KD", "1,3")
    arm_r, fr = _pair("BITIDY_CB_SERVO_ARMATURE", "0.02,0.2"), _pair("BITIDY_CB_SERVO_FRICTION", "0.02,0.2")
    eff, eff_g = _f("BITIDY_CB_SERVO_EFFORT", 1.47), _f("BITIDY_CB_SERVO_EFFORT_G", 1.2)
    ev = {}
    parts = servo.PARTS
    # BITIDY_CB_SERVO_PD=scale: randomize around this follower's per-joint SysID values instead of the shared absolute
    # ranges (published fits used absolute step targets; our deploy contract re-anchors the goal at 120 Hz, so joint
    # friction / gripper kp of the SysID asset carry the holding behaviour). Ranges: _KP_S (log-uniform), _KD_S, _ARM_S,
    # _FRIC_S.
    if os.environ.get("BITIDY_CB_SERVO_PD", "abs") == "scale":
        kp, kd = _pair("BITIDY_CB_SERVO_KP_S", "0.6,1.6"), _pair("BITIDY_CB_SERVO_KD_S", "0.6,1.6")
        arm_r, fr = _pair("BITIDY_CB_SERVO_ARM_S", "0.8,2.0"), _pair("BITIDY_CB_SERVO_FRIC_S", "0.6,1.5")
    op = "scale" if os.environ.get("BITIDY_CB_SERVO_PD", "abs") == "scale" else "abs"
    for arm in ARMS:
        allj = SceneEntityCfg(arm, joint_names=_JOINTS)
        ev[f"{arm}_servo_kp"] = EventTerm(func=imdp.randomize_actuator_gains, mode="reset", params={
            "asset_cfg": allj, "stiffness_distribution_params": kp, "operation": op, "distribution": "log_uniform"})
        ev[f"{arm}_servo_kd"] = EventTerm(func=imdp.randomize_actuator_gains, mode="reset", params={
            "asset_cfg": allj, "damping_distribution_params": kd, "operation": op, "distribution": "uniform"})
        ev[f"{arm}_servo_joint"] = EventTerm(func=imdp.randomize_joint_parameters, mode="reset", params={
            "asset_cfg": allj, "friction_distribution_params": fr, "armature_distribution_params": arm_r,
            "operation": op, "distribution": "uniform"})
        ev[f"{arm}_servo_eff"] = EventTerm(func=_set_effort_limit, mode="startup", params={
            "asset_cfg": SceneEntityCfg(arm, joint_names=_ARM_JOINTS), "limit": eff})
        ev[f"{arm}_servo_eff_g"] = EventTerm(func=_set_effort_limit, mode="startup", params={
            "asset_cfg": SceneEntityCfg(arm, joint_names=["gripper"]), "limit": eff_g})
    # sub-parts for ablation: kp / kd / arm (armature) / fric (frictionloss)
    for arm in ARMS:
        allj = SceneEntityCfg(arm, joint_names=_JOINTS)
        ev[f"{arm}_servo_arm"] = EventTerm(func=imdp.randomize_joint_parameters, mode="reset", params={
            "asset_cfg": allj, "armature_distribution_params": arm_r, "operation": op, "distribution": "uniform"})
        ev[f"{arm}_servo_fric"] = EventTerm(func=imdp.randomize_joint_parameters, mode="reset", params={
            "asset_cfg": allj, "friction_distribution_params": fr, "operation": op, "distribution": "uniform"})
    keep = (("pd", ("_servo_kp", "_servo_kd", "_servo_joint")), ("effort", ("_servo_eff", "_servo_eff_g")),
            ("kp", ("_servo_kp",)), ("kd", ("_servo_kd",)), ("arm", ("_servo_arm",)), ("fric", ("_servo_fric",)))
    return {k: v for k, v in ev.items() if any(p in parts and k.endswith(suf) for p, sufs in keep for suf in sufs)}


@configclass
class CupBasketEventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    objects = EventTerm(func=reset_objects, mode="reset")
    if PHYS_PARTS:
        locals().update(_phys_events())
    if servo.ON:
        locals().update(_servo_events())
    if PHYS_PARTS and os.environ.get("BITIDY_CB_PHYS_LOG"):
        print(f"BITIDY_CB_PHYS parts={PHYS_PARTS} gain=+-{_f('BITIDY_CB_PHYS_GAIN', 0.3)}", flush=True)


@configclass
class CupBasketRewardsCfg:
    milestones = RewTerm(func=milestones, weight=10.0)
    success = RewTerm(func=success, weight=200.0)
    dropped = RewTerm(func=mdp.is_terminated_term, weight=-30.0, params={"term_keys": ["dropped"]})
    if TILT_PEN > 0:
        tilt = RewTerm(func=tilt_penalty, weight=-TILT_PEN)
    if DISTURB_PEN > 0:
        disturb = RewTerm(func=disturb_penalty, weight=-DISTURB_PEN)
    if WALL_PEN > 0:
        wall = RewTerm(func=wall_penalty, weight=-WALL_PEN)
    if HTILT_PEN > 0:
        htilt = RewTerm(func=held_tilt_penalty, weight=-HTILT_PEN)
    if LOW_PEN > 0:
        low = RewTerm(func=low_traverse_penalty, weight=-LOW_PEN)


def _never_done(env) -> torch.Tensor:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


@configclass
class CupBasketTerminationsCfg:
    success = DoneTerm(func=cup_basket_success)
    dropped = DoneTerm(func=dropped)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CupBasketEnvCfg(base.BiHandoverEnvCfg):
    scene: CupBasketSceneCfg = CupBasketSceneCfg(num_envs=4096, env_spacing=1.2, replicate_physics=True)
    actions: CupBasketActionsCfg = CupBasketActionsCfg()
    observations: CupBasketObservationsCfg = CupBasketObservationsCfg()
    events: CupBasketEventsCfg = CupBasketEventsCfg()
    rewards: CupBasketRewardsCfg = CupBasketRewardsCfg()
    terminations: CupBasketTerminationsCfg = CupBasketTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = EPISODE_S
        if os.environ.get("BITIDY_CB_REPLAY", "0") == "1":  # mj_replay (11/22): the replay ends episodes, not the env
            self.terminations.success = DoneTerm(func=_never_done)  # kept (a reward term reads "dropped"), never fires
            self.terminations.dropped = DoneTerm(func=_never_done)
        for name in ("newton_mjwarp", "default"):
            physics = getattr(self.sim.physics, name, None)
            solver = getattr(physics, "solver_cfg", None)
            if solver is not None and hasattr(solver, "njmax"):
                solver.njmax = int(os.environ.get("BITIDY_CB_NJMAX", 3000))
                solver.nconmax = int(os.environ.get("BITIDY_CB_NCONMAX", 1500))
                # 11/23 soft Fin-Ray blades: MuJoCo needed Euler + elliptic cones (implicitfast blew the pinched vessel up)
                if os.environ.get("BITIDY_CB_INTEGRATOR"):
                    solver.integrator = os.environ["BITIDY_CB_INTEGRATOR"]
                cone = os.environ.get("BITIDY_CB_CONE") or ("elliptic" if os.environ.get("WX_FINRAY_PRB") == "1" else "")
                if cone:  # elliptic with the soft blades: Isaac rack 13-14/18 -> 17/18 (pyramidal let the cup pivot)
                    solver.cone = cone
            if physics is not None and os.environ.get("BITIDY_CB_SUBSTEPS") and hasattr(physics, "num_substeps"):
                physics.num_substeps = int(os.environ["BITIDY_CB_SUBSTEPS"])

    def play_mode(self):
        requested = self.scene.num_envs
        base.ManagerBasedRLEnvCfg.play_mode(self)
        self.scene.num_envs = requested
