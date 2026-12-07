"""Synthetic training data for the real-time cup / bowl / basket detector (YOLO11-seg, kind + pose classes).

``isaaclab play ... --external_callback isaaclab_tutorial.tasks.bimanual.det_record.install_det_record``
(``sim/wx_run.ps1 detrec <tag>``). The task's own episode logic is switched off (no terminations, rewards or
observations); every ``WX_DET_T`` control steps (a "cycle") all envs get a new random scene:

  scene   env reset events (desk / floor / photo walls / clutter / arm colours / paint9 paint error / wrist mount
          jitter / arm base jitter), then every vessel independently: absent (15 %), on the table upright / upside down
          / lying on its side (random yaw = random opening direction), nested on a same-kind vessel (upright stacks and
          inverted stacks), or inside a basket (upright / lying / upside down); 0-3 baskets in the task row or anywhere
          on the table, ~5 % upside down; objects touching each other (35 % of the placements start in contact),
          partly outside the image; both arms hidden in ~20 % of the cycles. ~30 % of the cycles recolour every
          vessel / basket with random colours (a third of those give all vessels one colour), the rest keep paint9.
  arms    each present arm servos its jaw tips (IK) to a random viewpoint 10-30 cm from a vessel (or a table point),
          jaws pointing at it, random wrist roll; a new viewpoint half way through the cycle.
  capture after the objects settled: the top camera (D435 colour, 1280 x 720, fx = 910.6, pose jittered +-3 cm /
          +-3 deg per cycle, TopAug lighting / exposure / blur / noise), and both wrist cameras twice per cycle (640 x
          480 renders through a random OV9732 lens: 100 +- 4 deg diagonal, barrel k1, principal point; TopAug with
          motion blur).

Written per image (``WX_DET_DIR``, split by cycle, ~10 % val):
  images/<split>/<name>.jpg     the augmented image
  masks/<split>/<name>.png      instance map (uint8): 0 background, 1 robot, 2-7 vessel obj0-5, 8-10 basket 0-2
  meta/<split>/<name>.json      camera K / pose (env frame), per object: kind, colour, pose class, tilt, world pose,
                                stack level, in-basket, visible pixels, speed
``sim/bimanual/det_labels.py`` (any Python with numpy / opencv, e.g. the yolo_new env) turns masks + meta into
Ultralytics YOLO-seg labels, data.yaml, per-view lists and a contact sheet.

Names: ``top_<tag>_<cycle>_<env>`` and ``wrist_<tag>_<cycle>_<env>_<L|R><k>``.
Stops once ``WX_DET_TOP`` top and ``WX_DET_WRIST`` wrist images are written (or after ``WX_DET_CYCLES`` cycles).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ("cup_upright", "cup_upside_down", "cup_lying", "bowl_upright", "bowl_upside_down", "bowl_lying",
           "basket_upright", "basket_upside_down", "basket_lying")
POSES = ("upright", "upside_down", "lying")
UPRIGHT_DEG, UPSIDE_DEG = 45.0, 135.0  # tilt of the vessel axis from +z: < 45 upright, > 135 upside down, else lying
EXTRA = tuple(int(v) for v in os.environ.get("WX_DET_EXTRA", "3,3").split(","))
"""Extra cups, bowls (obj6...) on top of the task's 3 + 3: scenes with up to 6 vessels of one kind."""


def vessel_kinds(cb) -> tuple:
    return tuple(cb.OBJ_TYPE) + (cb.CUP,) * EXTRA[0] + (cb.BOWL,) * EXTRA[1]


P_BASKET_INV = float(os.environ.get("WX_DET_P_BASKET_INV", "0.35"))  # v1a / v1b: 0.12
P_BASKET_LIE = float(os.environ.get("WX_DET_P_BASKET_LIE", "0.08"))  # v1c: basket standing on a long side (class 8)
P_FACE = float(os.environ.get("WX_DET_P_FACE", "0.4"))  # lying vessel on the table: opening toward the top camera +-35 deg
P_LEAN = float(os.environ.get("WX_DET_P_LEAN", "0.15"))  # vessel on the table leaning against a neighbour / basket wall
P_CUPBOWL = float(os.environ.get("WX_DET_P_CUPBOWL", "0.4"))  # a cup goes into a free upright bowl (if there is one)
P_PLATE = float(os.environ.get("WX_DET_P_PLATE", "0.6"))  # colour calibration plate on the table (no label)
LEAN_LO = tuple(float(v) for v in os.environ.get("WX_DET_LEAN_LO", "15,28").split(","))  # deg: leans labelled upright
LEAN_HI = tuple(float(v) for v in os.environ.get("WX_DET_LEAN_HI", "62,80").split(","))  # deg: leans labelled lying
PAL9 = {0: ("red", "yellow", "skyblue"), 1: ("pink", "aqua", "royal"), "basket": ("white", "violet", "jade")}
VIOLET_REAL = (0.2, 0.27, 0.46)
"""The real 'violet' basket as the D435 sees it (real/snapshots/scene3/color.png: lit floor sRGB ~0.23 0.31 0.41 next to
the white basket at 0.82 0.89 0.91, walls ~0.03 0.07 0.14): a dark navy, not the paint chip's 0.39 0.24 0.60."""
P_VIOLET_REAL = float(os.environ.get("WX_DET_P_VIOLET_REAL", "0.7"))
P_DARK = float(os.environ.get("WX_DET_P_DARK", "0.0"))  # v1d: share of envs with dark objects (navy / dark red / near black)
P_DARK_OBJ = float(os.environ.get("WX_DET_P_DARK_OBJ", "0.6"))  # in such an env, per object
GAIN_MIN = float(os.environ.get("WX_DET_GAIN_MIN", "0.5"))  # auto-exposure gain floor (v1d: 0.9, no crushing)
GAMMA_MAX = float(os.environ.get("WX_DET_GAMMA_MAX", "1.25"))  # optics gamma exponent max (> 1 darkens; v1d: 1.08)


def dark_colour(rng: random.Random, basket: bool):
    """A dark object colour (sRGB): navy / dark purple / near black baskets, dark red / blue / green / near black vessels."""
    if basket:
        c = rng.choices(("navy", "purple", "black", "violet_real"), (0.35, 0.25, 0.15, 0.25))[0]
        if c == "navy":
            return _hsv(rng.uniform(0.6, 0.67), rng.uniform(0.5, 0.85), rng.uniform(0.25, 0.5))
        if c == "purple":
            return _hsv(rng.uniform(0.7, 0.8), rng.uniform(0.45, 0.8), rng.uniform(0.25, 0.5))
        if c == "black":
            return _hsv(rng.random(), rng.uniform(0.0, 0.3), rng.uniform(0.06, 0.16))
        return VIOLET_REAL
    c = rng.choices(("red", "blue", "green", "black"), (0.35, 0.3, 0.15, 0.2))[0]
    if c == "red":
        return _hsv(rng.uniform(-0.02, 0.03), rng.uniform(0.6, 0.9), rng.uniform(0.3, 0.55))
    if c == "blue":
        return _hsv(rng.uniform(0.58, 0.68), rng.uniform(0.55, 0.9), rng.uniform(0.25, 0.5))
    if c == "green":
        return _hsv(rng.uniform(0.3, 0.42), rng.uniform(0.5, 0.85), rng.uniform(0.2, 0.4))
    return _hsv(rng.random(), rng.uniform(0.0, 0.3), rng.uniform(0.06, 0.16))


def _f(name, d):
    return float(os.environ.get(name, d))


# ---------------------------------------------------------------- small quaternion / footprint helpers (xyzw)


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qz(a):
    return (0.0, 0.0, math.sin(a / 2), math.cos(a / 2))


def qy(a):
    return (0.0, math.sin(a / 2), 0.0, math.cos(a / 2))


def qx(a):
    return (math.sin(a / 2), 0.0, 0.0, math.cos(a / 2))


def _local(fp, x, y):
    """Point in a box footprint's frame."""
    c, s = math.cos(fp[5]), math.sin(fp[5])
    dx, dy = x - fp[1], y - fp[2]
    return c * dx + s * dy, -s * dx + c * dy


def overlap(a, b, gap):
    """Footprints ('c', x, y, r) / ('b', x, y, hx, hy, yaw): closer than ``gap``?"""
    if a[0] == "c" and b[0] == "c":
        return math.hypot(a[1] - b[1], a[2] - b[2]) < a[3] + b[3] + gap
    if a[0] == "b" and b[0] == "c":
        a, b = b, a
    if a[0] == "c":
        lx, ly = _local(b, a[1], a[2])
        dx, dy = max(abs(lx) - b[3], 0.0), max(abs(ly) - b[4], 0.0)
        return math.hypot(dx, dy) < a[3] + gap
    d = (b[1] - a[1], b[2] - a[2])
    for yaw in (a[5], a[5] + math.pi / 2, b[5], b[5] + math.pi / 2):
        ax = (math.cos(yaw), math.sin(yaw))
        if abs(d[0] * ax[0] + d[1] * ax[1]) > support(a, ax) + support(b, ax) + gap:
            return False
    return True


def support(fp, d):
    if fp[0] == "c":
        return fp[3]
    c, s = math.cos(fp[5]), math.sin(fp[5])
    return fp[3] * abs(d[0] * c + d[1] * s) + fp[4] * abs(-d[0] * s + d[1] * c)


def inside_rect(fp, cx, cy, yaw, hx, hy):
    """Footprint fully inside the rectangle (centre, yaw, half sizes)?"""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = fp[1] - cx, fp[2] - cy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ex = support(fp, (c, s))
    ey = support(fp, (-s, c))
    return abs(lx) + ex <= hx and abs(ly) + ey <= hy


# ---------------------------------------------------------------- scene planner (per env, CPU)


class Planner:
    """Random scene layout for one env: baskets, vessels (poses / stacks / in basket), hidden objects."""

    def __init__(self, cb, region, view_ok, obstacles, props=(), cam_xy=(0.17, -1.0)):
        self.cb = cb
        self.cam_xy = cam_xy  # top camera eye (env frame) for the "opening toward the camera" bias
        self._tilt = 0.0
        self.kinds = vessel_kinds(cb)
        self.props = props  # (clutter index, height, horizontal reach) of small props that may stand on the table
        self.region = region  # x0, x1, y0, y1 (vessel / basket centres)
        self.view_ok = view_ok  # (x, y) -> bool (inside the nominal top image, with margin)
        self.obstacles = obstacles  # static footprints (distractor boxes)

    def _xy(self, rng, margin=0.0):
        x0, x1, y0, y1 = self.region
        return rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin)

    def plan(self, rng: random.Random, row_bk, bases, arms_on):
        cb = self.cb
        hu, hv = cb.IN_L / 2 + cb.B_WALL, cb.IN_W / 2 + cb.B_WALL
        foot = list(self.obstacles)
        for a in range(2):
            if arms_on[a]:
                foot.append(("c", bases[a][0], bases[a][1], 0.075))
        # ---- baskets
        nb = rng.choices((3, 2, 1, 0), (0.45, 0.27, 0.16, 0.12))[0]
        present = sorted(rng.sample(range(cb.N_BASKET), nb))
        row = rng.random() < 0.4
        baskets = []  # (j, x, y, yaw, inverted)
        for j in range(cb.N_BASKET):
            if j not in present:
                baskets.append(None)
                continue
            r_ = rng.random()
            mode = "lie" if r_ < P_BASKET_LIE else ("inv" if r_ < P_BASKET_LIE + P_BASKET_INV else "up")
            inv = mode != "up"  # no content
            ok = None
            if row and mode != "lie":
                x, y, yaw = row_bk[j]
                fp = ("b", x, y, hu, hv, yaw)
                if not any(overlap(fp, f, 0.002) for f in foot):
                    ok = (x, y, yaw)
            for _ in range(60 if ok is None else 0):
                x, y = self._xy(rng, 0.03)
                yaw = rng.uniform(-math.pi, math.pi) if rng.random() < 0.6 else rng.choice((0.0, math.pi / 2)) + rng.gauss(0, 0.15)
                fp = self._basket_fp(x, y, yaw, mode)
                if self.view_ok(x, y) and not any(overlap(fp, f, rng.choice((0.002, 0.01, 0.04))) for f in foot):
                    ok = (x, y, yaw)
                    break
            if ok is None:
                baskets.append(None)
                continue
            foot.append(self._basket_fp(ok[0], ok[1], ok[2], mode))
            baskets.append({"x": ok[0], "y": ok[1], "yaw": ok[2], "inv": inv, "mode": mode, "content": []})
        # ---- distractor props on the table (collision-free: kept clear of everything else)
        props = []
        if self.props and rng.random() < 0.5:
            for ci, h, reach in rng.sample(list(self.props), min(len(self.props), rng.randint(1, 3))):
                for _ in range(30):
                    x, y = self._xy(rng, 0.02)
                    fp = ("c", x, y, reach + 0.005)
                    if self.view_ok(x, y) and not any(overlap(fp, f, 0.003) for f in foot):
                        foot.append(fp)
                        props.append((ci, x, y, h, rng.uniform(-math.pi, math.pi)))
                        break
        # ---- vessels: random count per kind (0-6 cups, 0-6 bowls, at least one vessel)
        kinds = self.kinds
        idx = {k: [i for i, t in enumerate(kinds) if t == k] for k in (cb.CUP, cb.BOWL)}
        w = (0.07, 0.17, 0.2, 0.2, 0.15, 0.12, 0.09)
        order = []
        for k in (cb.CUP, cb.BOWL):
            m = rng.choices(range(len(w)), w)[0]
            order += rng.sample(idx[k], min(m, len(idx[k])))
        if not order:
            order = [rng.randrange(len(kinds))]
        rng.shuffle(order)
        order.sort(key=lambda i: kinds[i] != cb.BOWL)  # bowls first: a cup may then go into a free upright bowl
        objs = [None] * len(kinds)
        for i in order:
            kind = kinds[i]
            g = cb.GEO[kind]
            plan = None
            r = rng.random()
            # nest on a same-kind vessel that is the top of its stack (upright anywhere, inverted on the table)
            tops = [k for k in range(len(kinds)) if objs[k] is not None and kinds[k] == kind and objs[k]["top"]
                    and objs[k]["pose"] in ("upright", "upside_down") and objs[k]["level"] < 3]
            bowls = [k for k in range(len(kinds)) if objs[k] is not None and kinds[k] == cb.BOWL and objs[k]["top"]
                     and objs[k]["pose"] == "upright" and not objs[k].get("has_cup")]
            if kind == cb.CUP and bowls and rng.random() < P_CUPBOWL:
                k = rng.choice(bowls)
                plan = self._in_bowl(rng, g, objs[k], k)
                objs[k]["top"] = False
                objs[k]["has_cup"] = True
            elif tops and r < 0.35:
                k = rng.choice(tops)
                b = objs[k]
                jit = 0.0015
                plan = {"pose": b["pose"], "x": b["x"] + rng.uniform(-jit, jit), "y": b["y"] + rng.uniform(-jit, jit),
                        "z": b["z"] + g["pitch"] + 0.0012, "yaw": rng.uniform(-math.pi, math.pi), "level": b["level"] + 1,
                        "basket": b["basket"], "on": k, "fp": None}
                b["top"] = False
            elif r < 0.6 and any(bk is not None and not bk["inv"] for bk in baskets):
                plan = self._in_basket(rng, g, baskets)
            if plan is None:
                plan = self._on_table(rng, g, foot)
            if plan is None:
                continue
            plan["top"] = True
            objs[i] = plan
            if plan["fp"] is not None and plan["basket"] is None:
                foot.append(plan["fp"])
        return baskets, objs, props

    def _basket_fp(self, x, y, yaw, mode):
        cb = self.cb
        hu, hv = cb.IN_L / 2 + cb.B_WALL, cb.IN_W / 2 + cb.B_WALL
        if mode != "lie":
            return ("b", x, y, hu, hv, yaw)
        # on a long side (rotated about body x by +90 deg): the walls extend from the origin along world -v (yaw)
        c, s_ = math.cos(yaw), math.sin(yaw)
        h = cb.B_WALL_H / 2
        return ("b", x + s_ * h, y - c * h, hu, h + 0.002, yaw)

    def _in_bowl(self, rng, g, bowl, k):
        """A cup dropped into an upright bowl (upright / tilted / lying / upside down); it settles under physics."""
        gb = self.cb.GEO[self.cb.BOWL]
        pose = rng.choices(("upright", "tilt", "lying", "upside_down"), (0.3, 0.25, 0.35, 0.1))[0]
        top = bowl["z"] + gb["rim"] + 0.003  # the cup's lowest point starts just over the bowl rim
        x, y = bowl["x"] + rng.uniform(-0.006, 0.006), bowl["y"] + rng.uniform(-0.006, 0.006)
        yaw = rng.uniform(-math.pi, math.pi)
        p = {"pose": pose, "yaw": yaw, "level": 0, "basket": bowl["basket"], "on": None, "in_bowl": k, "fp": None}
        if pose == "upright":
            p.update(x=x, y=y, z=top)
        elif pose == "upside_down":
            p.update(x=x, y=y, z=top + g["rim"])
        elif pose == "tilt":
            th = math.radians(rng.uniform(*(LEAN_LO if rng.random() < 0.4 else LEAN_HI)))
            p.update(x=x, y=y, z=top + g["r_bot"] * math.sin(th) + 0.002, tilt=th)
        else:
            q = self._pose_plan(rng, g, "lying", x, y, yaw, top)
            p.update(x=q["x"], y=q["y"], z=q["z"])
        return p

    def _pose_plan(self, rng, g, pose, cx, cy, yaw, surface):
        """Vessel origin / quaternion for a pose with its footprint centred at (cx, cy)."""
        a = g["alpha"]
        if pose == "lean":  # axis tilted by self._tilt toward yaw, resting on the bottom edge; footprint = its shadow
            th = self._tilt
            L = g["h"] * math.sin(th) + (g["r_top"] + g["r_bot"]) * math.cos(th)
            back = 0.5 * L - g["r_bot"] * math.cos(th)
            return {"x": cx - back * math.cos(yaw), "y": cy - back * math.sin(yaw),
                    "z": surface + g["r_bot"] * math.sin(th) + 0.002, "yaw": yaw, "tilt": th,
                    "fp": ("b", cx, cy, L / 2 + 0.001, g["r_top"] + 0.001, yaw)}
        if pose == "upright":
            return {"x": cx, "y": cy, "z": surface + 0.001, "yaw": yaw, "fp": ("c", cx, cy, g["r_top"])}
        if pose == "upside_down":
            return {"x": cx, "y": cy, "z": surface + g["rim"] + 0.0015, "yaw": yaw, "fp": ("c", cx, cy, g["r_top"])}
        # lying: axis tilted up by alpha toward the opening (yaw); footprint centre half way along the axis
        L = g["h"] * math.cos(a) + g["r_top"] * math.sin(a)
        ox, oy = cx - 0.5 * g["h"] * math.cos(yaw), cy - 0.5 * g["h"] * math.sin(yaw)
        return {"x": ox, "y": oy, "z": surface + g["r_bot"] * math.cos(a) + 0.002, "yaw": yaw,
                "fp": ("b", cx, cy, L / 2 + 0.002, g["r_top"] + 0.001, yaw)}

    def _on_table(self, rng, g, foot):
        pose = rng.choices(POSES, (0.22, 0.36, 0.42))[0]
        if rng.random() < P_LEAN and foot:
            pose = "lean"
            self._tilt = math.radians(rng.uniform(*(LEAN_LO if rng.random() < 0.3 else LEAN_HI)))
        face = pose == "lying" and rng.random() < P_FACE
        touch = rng.random() < 0.4 or pose == "lean"
        for t in range(80):
            yaw = rng.uniform(-math.pi, math.pi)
            if touch and t < 40 and foot:
                f = rng.choice(foot)
                th = rng.uniform(-math.pi, math.pi)
                d = (math.cos(th), math.sin(th))
                if pose == "lean":
                    yaw = th + math.pi  # lean toward the neighbour
                elif face:
                    yaw = math.atan2(self.cam_xy[1] - f[2], self.cam_xy[0] - f[1]) + math.radians(rng.uniform(-35, 35))
                probe = self._pose_plan(rng, g, pose, 0.0, 0.0, yaw, 0.0)["fp"]
                dist = support(f, d) + support(probe, d) + rng.uniform(0.0005, 0.004)
                cx, cy = f[1] + dist * d[0], f[2] + dist * d[1]
                x0, x1, y0, y1 = self.region
                if not (x0 < cx < x1 and y0 < cy < y1):
                    continue
            else:
                if pose == "lean":
                    continue
                cx, cy = self._xy(rng)
                if face:
                    yaw = math.atan2(self.cam_xy[1] - cy, self.cam_xy[0] - cx) + math.radians(rng.uniform(-35, 35))
            p = self._pose_plan(rng, g, pose, cx, cy, yaw, self.cb.TABLE_TOP)
            if not self.view_ok(cx, cy):
                continue
            if any(overlap(p["fp"], f, 0.0005 if pose != "lean" else -0.004) for f in foot):
                continue
            p.update(pose=pose, level=0, basket=None, on=None, facing=face)
            return p
        return None

    def _in_basket(self, rng, g, baskets):
        cb = self.cb
        cand = [j for j, b in enumerate(baskets) if b is not None and not b["inv"]]
        j = rng.choice(cand)
        b = baskets[j]
        pose = rng.choices(POSES, (0.4, 0.22, 0.38))[0]
        m = 0.002
        c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
        for _ in range(40):
            u, v = rng.uniform(-cb.IN_L / 2, cb.IN_L / 2), rng.uniform(-cb.IN_W / 2, cb.IN_W / 2)
            cx, cy = b["x"] + c * u - s * v, b["y"] + s * u + c * v
            yaw = rng.uniform(-math.pi, math.pi)
            p = self._pose_plan(rng, g, pose, cx, cy, yaw, cb.FLOOR_Z)
            if not inside_rect(p["fp"], b["x"], b["y"], b["yaw"], cb.IN_L / 2 - m, cb.IN_W / 2 - m):
                continue
            if any(overlap(p["fp"], f, 0.001) for f in b["content"]):
                continue
            b["content"].append(p["fp"])
            p.update(pose=pose, level=0, basket=j, on=None)
            return p
        return None


def vessel_quat(pose, yaw, alpha, tilt=0.0):
    if pose in ("lean", "tilt"):  # axis tilted by ``tilt`` toward yaw
        return qmul(qz(yaw), qy(tilt))
    if pose == "upright":
        return qz(yaw)
    if pose == "upside_down":
        return qmul(qz(yaw), qx(math.pi))
    return qmul(qz(yaw), qy(math.pi / 2 - alpha))


# ---------------------------------------------------------------- random colours


def _hsv(h, sat, v):
    import colorsys

    return colorsys.hsv_to_rgb(h % 1.0, min(max(sat, 0.0), 1.0), min(max(v, 0.0), 1.0))


def _extreme(rng: random.Random, baskets=()):
    """One 'extreme' colour (sRGB-ish): saturated, any RGB, near-white, near-black, grey, or a basket's colour."""
    c = rng.choices(("sat", "any", "light", "dark", "grey", "basket"), (0.33, 0.15, 0.13, 0.15, 0.12, 0.12))[0]
    if c == "basket" and baskets:
        b = rng.choice(baskets)
        return tuple(min(max(v + rng.uniform(-0.05, 0.05), 0.0), 1.0) for v in b)
    if c in ("sat", "basket"):
        return _hsv(rng.random(), rng.uniform(0.6, 1.0), rng.uniform(0.45, 1.0))
    if c == "any":
        return (rng.random(), rng.random(), rng.random())
    if c == "light":
        return _hsv(rng.random(), rng.uniform(0.0, 0.15), rng.uniform(0.85, 1.0))
    if c == "dark":
        return _hsv(rng.random(), rng.uniform(0.0, 0.8), rng.uniform(0.02, 0.18))
    return _hsv(0.0, 0.0, rng.uniform(0.15, 0.85))


def _paint_error(rgb, rng: random.Random, hue_deg=8.0, sat=(0.6, 1.1), val=(0.85, 1.12)):
    import colorsys

    h, s_, v = colorsys.rgb_to_hsv(*rgb)
    return _hsv(h + rng.uniform(-hue_deg, hue_deg) / 360.0, s_ * rng.uniform(*sat), v * rng.uniform(*val))


def scene_colours(rng: random.Random, kinds, extreme: bool, paint_srgb: dict):
    """Per object (vessels in ``kinds`` order, then 3 baskets): (names, srgb, render diffuse, roughness).
    paint9-like: the kind's paints (the first three of a kind distinct), paint error per object, one camera gamma per
    env (+-0.15 per object). Extreme: baskets / vessels from ``_extreme`` with shared colours (all vessels one colour
    25 %, a 2-3 colour set 25 %), per-object paint error, glossy (roughness 0.05-0.3) or matte (0.3-1)."""
    if not extreme:
        names, pools = [], {0: [], 1: []}
        for t in kinds:
            if not pools[t]:
                pools[t] = list(PAL9[t])
                rng.shuffle(pools[t])
            names.append(pools[t].pop())
        names += rng.sample(PAL9["basket"], 3)
        base = [VIOLET_REAL if nm == "violet" and rng.random() < P_VIOLET_REAL else paint_srgb[nm] for nm in names]
        srgb = [_paint_error(c, rng) for c in base]
        gam = rng.uniform(1.0, 2.2)
        diff = [tuple(max(v, 1e-3) ** (gam + rng.uniform(-0.15, 0.15)) for v in c) for c in srgb]
        rough = [rng.uniform(0.35, 0.85) for _ in names]
        return names, srgb, diff, rough
    bk = [_extreme(rng) for _ in range(3)]
    mode = rng.random()
    if mode < 0.25:
        shared = [_extreme(rng, bk)]
    elif mode < 0.5:
        shared = [_extreme(rng, bk) for _ in range(rng.randint(2, 3))]
    else:
        shared = None
    ves = [rng.choice(shared) if shared else _extreme(rng, bk) for _ in kinds]
    srgb = [_paint_error(c, rng, 10.0, (0.7, 1.15), (0.85, 1.15)) for c in ves + bk]
    gam = rng.uniform(1.0, 2.2)
    diff = [tuple(max(v, 1e-3) ** gam for v in c) for c in srgb]
    rough = [rng.uniform(0.05, 0.3) if rng.random() < 0.35 else rng.uniform(0.3, 1.0) for _ in srgb]
    return ["random"] * len(srgb), srgb, diff, rough


def desk_colour(rng: random.Random):
    """Cloth / table when not black: grey, white, wood, saturated or dark colour (render diffuse)."""
    c = rng.choices(("grey", "white", "wood", "sat", "darkcol"), (0.25, 0.15, 0.2, 0.2, 0.2))[0]
    if c == "grey":
        rgb = _hsv(0, 0, rng.uniform(0.08, 0.6))
    elif c == "white":
        rgb = _hsv(rng.random(), rng.uniform(0, 0.08), rng.uniform(0.7, 0.95))
    elif c == "wood":
        rgb = _hsv(rng.uniform(0.05, 0.11), rng.uniform(0.35, 0.7), rng.uniform(0.3, 0.8))
    elif c == "sat":
        rgb = _hsv(rng.random(), rng.uniform(0.4, 1.0), rng.uniform(0.3, 0.9))
    else:
        rgb = _hsv(rng.random(), rng.uniform(0.3, 1.0), rng.uniform(0.05, 0.25))
    return tuple(max(v, 1e-3) ** 2.0 for v in rgb)


# ---------------------------------------------------------------- colour calibration plate (cad/calib)

PLATE_TEX = os.environ.get("WX_DET_PLATE_TEX", r"D:\work\so101-cupbasket-handoff\cad\calib\color_plate_top.png")
PLATE_WH = (0.2, 0.2)
PLATE_T = 0.002  # visual thickness (the real plate is 3 mm; collision-free, objects sink <= 1 mm into it)


def _plate_usd() -> str:
    """200 x 200 mm plate: top quad with the plate's top-view texture (OmniPBR, like wx_bg's photo panels), white
    sides / bottom. Origin = bottom centre, top face at +PLATE_T, texture up (tag 20 top-left) = +y."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    out_dir = os.path.expanduser(os.environ.get("WX_BG_CACHE", "~/.cache/wx_bg"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "calib_plate_v1.usda")
    if os.path.exists(path):
        return path
    w, h = PLATE_WH
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/Plate")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/Plate/top")
    z = PLATE_T
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-w / 2, -h / 2, z), Gf.Vec3f(w / 2, -h / 2, z), Gf.Vec3f(w / 2, h / 2, z),
                                      Gf.Vec3f(-w / 2, h / 2, z)]))
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * 4))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-w / 2, -h / 2, z), Gf.Vec3f(w / 2, h / 2, z)]))
    stp = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    stp.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    mat = UsdShade.Material.Define(st, "/Plate/Looks/tex")
    sh = UsdShade.Shader.Define(st, "/Plate/Looks/tex/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.abspath(PLATE_TEX).replace("\\", "/")))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6)
    o = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name in ("surface", "displacement", "volume"):
        mat.CreateOutput(f"mdl:{name}", Sdf.ValueTypeNames.Token).ConnectToSource(o)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    # white body (sides + bottom) just under the textured top
    b = UsdGeom.Mesh.Define(st, "/Plate/body")
    zt = z - 0.0002
    pts = [(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0),
           (-w / 2, -h / 2, zt), (w / 2, -h / 2, zt), (w / 2, h / 2, zt), (-w / 2, h / 2, zt)]
    quads = [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    b.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*q) for q in pts]))
    b.CreateFaceVertexCountsAttr([4] * len(quads))
    b.CreateFaceVertexIndicesAttr([i for q in quads for i in q])
    b.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-w / 2, -h / 2, 0), Gf.Vec3f(w / 2, h / 2, zt)]))
    wm = UsdShade.Material.Define(st, "/Plate/Looks/white")
    ws = UsdShade.Shader.Define(st, "/Plate/Looks/white/Shader")
    ws.CreateIdAttr("UsdPreviewSurface")
    ws.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.85, 0.85))
    ws.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    wm.CreateSurfaceOutput().ConnectToSource(ws.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(wm)
    st.GetRootLayer().Save()
    return path


def _spawn_plate(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import UsdPhysics

    import isaaclab.sim as sim_utils

    usd = _plate_usd()
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.1)
    child = prim.GetStage().DefinePrim(f"{prim_path}/plate", "Xform")
    child.GetReferences().AddReference(usd)
    return prim


def _plate_cfg():
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.sim.utils import clone
    from isaaclab.utils.configclass import configclass

    @configclass
    class PlateSpawnCfg(SpawnerCfg):
        func = clone(_spawn_plate)

    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/CalibPlate", spawn=PlateSpawnCfg(),
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(2.5, -2.5, -6.0)))


# ---------------------------------------------------------------- scene / task with the extra vessels


def _det_env_cfg():
    from isaaclab.assets import RigidObjectCfg, VisualMaterialCfg
    from isaaclab.utils.configclass import configclass

    from . import cup_basket_env_cfg as cb
    from . import wx_env

    kinds = vessel_kinds(cb)
    ns = {}
    for i in range(cb.N_OBJ, len(kinds)):
        ns[f"obj{i}"] = RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Obj{i}",
                                       spawn=cb.VesselSpawnCfg(kind=kinds[i], color=cb.OBJ_COLORS[3 * kinds[i]]),
                                       init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0 + 0.3 * i, 3.0, -3.0)))
    for i in range(len(kinds)):
        ns[f"obj{i}_visual"] = VisualMaterialCfg(prim_path=f"{{ENV_REGEX_NS}}/Obj{i}/Looks/paint", spawn=None,
                                                 channels=("color", "roughness"))
    for j in range(cb.N_BASKET):
        ns[f"basket{j}_visual"] = VisualMaterialCfg(prim_path=f"{{ENV_REGEX_NS}}/Basket{j}/Looks/paint", spawn=None,
                                                    channels=("color", "roughness"))
    if P_PLATE > 0:
        ns["calib_plate"] = _plate_cfg()

    def __post_init__(self):
        wx_env.WristSceneCfg.__post_init__(self)
        for i in range(cb.N_OBJ, len(kinds)):
            getattr(self, f"obj{i}").spawn.semantic_tags = [("class", f"obj{i}")]

    ns["__post_init__"] = __post_init__
    ns["__module__"] = __name__
    DetSceneCfg = configclass(type("DetSceneCfg", (wx_env.WristSceneCfg,), ns))

    @configclass
    class DetEnvCfg(wx_env.WristEnvCfg):
        scene: DetSceneCfg = DetSceneCfg(num_envs=32, env_spacing=wx_env.ENV_SPACING, replicate_physics=True)

    return DetEnvCfg


def __getattr__(name: str):
    if name == "DetEnvCfg":
        cfg = _det_env_cfg()
        globals()[name] = cfg
        return cfg
    raise AttributeError(name)


TASK = "BiTidy-DetRec-SO101"


def register() -> None:
    import gymnasium as gym

    if TASK not in gym.registry:
        gym.register(id=TASK, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": f"{__name__}:DetEnvCfg",
                             "rsl_rl_cfg_entry_point": f"{__package__}.agents:BiCupBasketPPORunnerCfg",
                             "default_agent": "rsl_rl"})


def instance_lut(id_to_labels: dict, nv: int) -> dict:
    """Renderer id -> 0 bg / 1 robot / 2 + i vessel obj<i> / 2 + nv + j basket<j>."""
    import re

    out = {}
    for k, v in id_to_labels.items():
        if isinstance(k, tuple):
            k = k[0] if len(k) == 1 else k
        if isinstance(k, str) and k.strip("()").replace(",", "").strip().isdigit():
            k = int(k.strip("()").split(",")[0])
        if not isinstance(k, int):
            continue
        path = (v if isinstance(v, str) else str(v)).lower()
        m = re.search(r"obj(\d+)", path)
        if m:
            out[k] = 2 + int(m.group(1))
            continue
        m = re.search(r"basket(\d+)", path)
        if m:
            out[k] = 2 + nv + int(m.group(1))
            continue
        if "robot" in path:
            out[k] = 1
    return out


# ---------------------------------------------------------------- the recorder


def install_det_record() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from torchvision.io import encode_jpeg

    from . import wx_student

    wx_student.register()
    register()
    inner_step = RslRlVecEnvWrapper.step
    out = os.path.expanduser(os.environ.get("WX_DET_DIR", "~/wx/sim_det"))
    tag = os.environ.get("WX_DET_TAG", "0")
    T_CYC = int(_f("WX_DET_T", 36))
    SWITCH = int(_f("WX_DET_SWITCH", 20))
    WR_AT = tuple(int(v) for v in os.environ.get("WX_DET_WR_AT", f"{SWITCH - 1},{T_CYC}").split(","))
    TOP_N, WR_N = int(_f("WX_DET_TOP", 6000)), int(_f("WX_DET_WRIST", 4000))
    MAX_CYC = int(_f("WX_DET_CYCLES", 1e9))
    P_RAND, P_NOARM = _f("WX_DET_P_RANDCOL", 0.5), _f("WX_DET_P_NOARM", 0.15)
    P_DESK = _f("WX_DET_P_DESK", 0.3)
    NEAR, FAR = _f("WX_DET_NEAR", 0.25), _f("WX_DET_FAR", 0.98)  # object band: horizontal distance in front of the top camera (m)
    CAM_POS, CAM_ROT = _f("WX_DET_CAM_POS", 0.05), _f("WX_DET_CAM_ROT", 5.0)
    FX_REAL = _f("WX_DET_FX", 910.6)  # D435 colour at 1280 x 720
    VAL_EVERY = int(_f("WX_DET_VAL_EVERY", 10))
    MIN_PX = int(_f("WX_DET_MIN_PX", 150))
    P_EMPTY = _f("WX_DET_P_EMPTY", 0.05)
    AE = os.environ.get("WX_DET_AE", "1") == "1"
    AE_TOP = tuple(float(v) for v in os.environ.get("WX_DET_AE_TOP", "45,110").split(","))
    AE_WR = tuple(float(v) for v in os.environ.get("WX_DET_AE_WRIST", "40,110").split(","))
    for d in ("images", "masks", "meta"):
        for s in ("train", "val"):
            os.makedirs(os.path.join(out, d, s), exist_ok=True)
    seed = int(os.environ.get("SEED", "0"))
    rng = random.Random(seed * 7907 + 13)
    torch.manual_seed(seed * 31 + 7)
    pool = ThreadPoolExecutor(8)
    st: dict = {"t": 0, "cycle": 0, "top": 0, "wr": 0, "t0": None, "pending": [], "cls": np.zeros((2, len(CLASSES)), int)}

    # ------------------------------------------------------------ setup (first step)
    def setup(env):
        from . import cup_basket_env_cfg as cb
        from . import env_cfg as base
        from . import scripted
        from . import wx_real as R
        from . import wx_top
        from .scripted import ArmIK

        n, dev = env.num_envs, env.device
        st.update(cb=cb, base=base, R=R, n=n, dev=dev)
        # the task's episode logic off: no terminations / rewards, observations frozen (the dummy policy ignores them)
        cached = env.observation_manager.compute()
        env.observation_manager.compute = lambda *a, **k: cached
        env.termination_manager.compute = lambda *a, **k: torch.zeros(n, dtype=torch.bool, device=dev)
        env.reward_manager.compute = lambda *a, **k: torch.zeros(n, device=dev)
        arm_scale = _f("WX_DET_ARM_SCALE", scripted.ARM_SCALE)
        if arm_scale != scripted.ARM_SCALE:  # faster arm servo (both the IK's action scaling and the action terms)
            scripted.ARM_SCALE = arm_scale
            for name in ("left_arm", "right_arm"):
                term = env.action_manager.get_term(name)
                term._scale = arm_scale if not torch.is_tensor(term._scale) else torch.full_like(term._scale, arm_scale)
        st["ik"] = [ArmIK(env, a) for a in cb.ARMS]
        # cameras
        cam = env.scene.sensors["top_cam"]
        st["topW"], st["topH"] = wx_top.W, wx_top.H
        st["fx"] = wx_top.W * wx_top.FOCAL / wx_top.APERTURE
        eye, f, r, up = wx_top._basis(wx_top.EYE, wx_top.LOOK)
        st["basis"] = (eye.float(), f.float(), r.float(), up.float())
        # desk region for vessel / basket centres (stay before the clutter at the far end, y <= 0.42)
        desk = env.cfg.scene.desk
        sx, sy, _ = desk.spawn.size
        px, py, _ = desk.init_state.pos
        dx0, dx1, dy0, dy1 = px - sx / 2, px + sx / 2, py - sy / 2, py + sy / 2
        # real scene3 (T_world_cam of real/snapshots/scene3/loc_d435): objects 0.35-0.95 m in front of the camera
        ey = float(eye[1])
        region = (dx0 + 0.02, dx1 - 0.02, max(dy0 + 0.02, ey + NEAR), min(dy1 - 0.02, 0.42, ey + FAR))
        e_, f_, r_, u_ = (v.tolist() for v in st["basis"])
        W, H, fx = st["topW"], st["topH"], st["fx"]

        def view_ok(x, y, z=cb.TABLE_TOP + 0.02, m=0.06):
            d = (x - e_[0], y - e_[1], z - e_[2])
            zc = d[0] * f_[0] + d[1] * f_[1] + d[2] * f_[2]
            if zc <= 0.05:
                return False
            u = W / 2 + fx * (d[0] * r_[0] + d[1] * r_[1] + d[2] * r_[2]) / zc
            v = H / 2 - fx * (d[0] * u_[0] + d[1] * u_[1] + d[2] * u_[2]) / zc
            return -m * W < u < (1 + m) * W and -m * H < v < (1 + m) * H

        obstacles = []
        for nm in ("distractor0", "distractor1", "distractor2"):
            c = getattr(env.cfg.scene, nm, None)
            if c is not None:
                ox, oy, _ = c.init_state.pos
                obstacles.append(("b", ox, oy, c.spawn.size[0] / 2 + 0.005, c.spawn.size[1] / 2 + 0.005, 0.0))
        from . import wx_env

        props = []
        if wx_env.CLUTTER and wx_env.CLUTTER_REAL:
            for i, (rel, big) in enumerate(wx_env.REAL_PROPS):
                h, reach = wx_env.PROP_DIMS.get(i, (0.1, 0.1))
                if not big and h < 0.25 and reach < 0.12:
                    props.append((i, h, reach))
        st["planner"] = Planner(cb, region, view_ok, obstacles, props, cam_xy=(float(eye[0]), float(eye[1])))
        st["region"] = region
        st["view_ok"] = view_ok
        from . import finray as FR

        st["finray"] = FR.ON
        st["finray_mats"] = [env.scene[k] for k in ("finray_paint_lf", "finray_paint_lm", "finray_paint_rf", "finray_paint_rm")
                             if k in env.scene.keys()]
        print(f"WX_DET gripper={'finray' if FR.ON else 'stock'} finray materials={len(st['finray_mats'])} "
              f"plate={'calib_plate' in env.scene.keys()} P_PLATE={P_PLATE} P_BASKET_INV={P_BASKET_INV} P_BASKET_LIE={P_BASKET_LIE} "
              f"P_FACE={P_FACE} P_LEAN={P_LEAN} P_CUPBOWL={P_CUPBOWL}", flush=True)
        st["kinds"] = vessel_kinds(cb)
        st["nv"] = NV = len(st["kinds"])
        st["top_aug"] = R.TopAug(n, dev, motion_blur=True, jpeg_on=False, scale=float(os.environ.get("WX_DET_AUG_TOP", "1.0")))
        st["wr_aug"] = R.TopAug(2 * n, dev, motion_blur=True, jpeg_on=False, scale=float(os.environ.get("WX_DET_AUG_WRIST", "0.9")))
        # instance-id lookup tables (renderer id -> 0 bg / 1 robot / 2-7 obj / 8-10 basket)
        st["lut"] = {}
        for name in ("top_cam", "wrist_left", "wrist_right"):
            c = env.scene.sensors[name]
            info = c.data.info
            seginfo = info["semantic_segmentation"] if isinstance(info, dict) else info[0]["semantic_segmentation"]
            id2 = seginfo.get("idToLabels", seginfo.get("idToSemantics", seginfo)) if isinstance(seginfo, dict) else seginfo
            lut = instance_lut(id2, NV)
            t = torch.zeros(max(list(lut.keys()) + [0]) + 2, dtype=torch.uint8, device=dev)
            for k, v in lut.items():
                t[k] = v
            st["lut"][name] = t
            print(f"WX_DET lut {name}: {len(id2)} ids -> classes {sorted(set(lut.values()))}", flush=True)
        print(f"WX_DET vessels {NV} (kinds {st['kinds']}), table props {[p[0] for p in props]}", flush=True)
        print(f"WX_DET out={out} n={n} cycle={T_CYC} steps (wrist at {WR_AT}) top {W}x{H} fx={fx:.1f} region={tuple(round(v, 3) for v in region)} "
              f"target top={TOP_N} wrist={WR_N}", flush=True)

    # ------------------------------------------------------------ new cycle
    def new_cycle(env):
        cb, n, dev = st["cb"], st["n"], st["dev"]
        ids = torch.arange(n, device=dev)
        env._reset_idx(ids)  # all reset events: appearance, clutter, backgrounds, arm bases, paint9 error, mounts
        state = cb._state(env)
        row_bk = state["basket"].cpu().tolist()
        bases = (torch.tensor(cb.BASES, device=dev).unsqueeze(0) + state["base_off"].view(n, 2, 3)[..., :2]).cpu().tolist()
        origins = env.scene.env_origins
        arms_on = [[rng.random() >= P_NOARM] * 2 for _ in range(n)]
        for e in range(n):
            if arms_on[e][0] and rng.random() < 0.1:  # one arm away now and then
                arms_on[e][rng.randrange(2)] = False
        plans = []
        P = st["planner"]
        for e in range(n):
            plans.append(P.plan(rng, row_bk[e], bases[e], arms_on[e]))
        # ---- write poses
        zeros6 = torch.zeros((n, 6), device=dev)
        hu, hv = cb.IN_L / 2 + cb.B_WALL, cb.IN_W / 2 + cb.B_WALL
        for j in range(cb.N_BASKET):
            pose = torch.zeros((n, 7), device=dev)
            for e in range(n):
                b = plans[e][0][j]
                if b is None:
                    pose[e, :3] = torch.tensor((-3.0 + 0.4 * j, -3.0, -4.0))
                    pose[e, 6] = 1.0
                    continue
                q = qz(b["yaw"])
                z = cb.TABLE_TOP
                if b["mode"] == "inv":
                    q = qmul(q, qx(math.pi))
                    z = cb.TABLE_TOP + cb.B_WALL_H + 0.001
                elif b["mode"] == "lie":  # on its long side: body y -> up, the open face (body z) looks along -v
                    q = qmul(q, qx(math.pi / 2))
                    z = cb.TABLE_TOP + cb.IN_W / 2 + cb.B_WALL + 0.001
                pose[e, :3] = torch.tensor((b["x"], b["y"], z))
                pose[e, 3:] = torch.tensor(q)
            pose[:, :3] += origins
            env.scene[f"basket{j}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene[f"basket{j}"].write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        for i in range(st["nv"]):
            g = cb.GEO[st["kinds"][i]]
            pose = torch.zeros((n, 7), device=dev)
            for e in range(n):
                p = plans[e][1][i]
                if p is None:
                    pose[e, :3] = torch.tensor((3.0 + 0.3 * i, 3.0, -3.0))
                    pose[e, 6] = 1.0
                    continue
                pose[e, :3] = torch.tensor((p["x"], p["y"], p["z"]))
                pose[e, 3:] = torch.tensor(vessel_quat(p["pose"], p["yaw"], g["alpha"], p.get("tilt", 0.0)))
            pose[:, :3] += origins
            env.scene[f"obj{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene[f"obj{i}"].write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        # ---- arms away (root under the floor)
        for a, name in enumerate(cb.ARMS):
            off = torch.tensor([not arms_on[e][a] for e in range(n)], device=dev)
            if bool(off.any()):
                k = off.nonzero().squeeze(-1)
                pose = torch.zeros((len(k), 7), device=dev)
                pose[:, :3] = torch.tensor((-3.0 + 1.0 * a, 3.0, -5.0), device=dev)
                pose[:, 6] = 1.0
                pose[:, :3] += origins[k]
                env.scene[name].write_root_link_pose_to_sim_index(root_pose=pose, env_ids=k)
        st["arms_on"] = torch.tensor(arms_on, device=dev)
        # ---- colours: every vessel / basket per env, paint9-like or extreme (P_RAND); the cloth not black 25 %
        nv = st["nv"]
        st["col"], st["names"], st["extreme"] = [], [], []
        diff, rough = [], []
        for e in range(n):
            ex = rng.random() < P_RAND
            names, srgb, d_, r_ = scene_colours(rng, st["kinds"], ex, cb.PAINT_SRGB)
            dark = rng.random() < P_DARK
            if dark:  # v1d: dark objects (mostly on the black cloth, below)
                gam = rng.uniform(1.9, 2.2)
                names, srgb, d_ = list(names), list(srgb), list(d_)
                for k in range(len(srgb)):
                    if rng.random() < P_DARK_OBJ:
                        c = _paint_error(dark_colour(rng, k >= nv), rng, 6.0, (0.85, 1.1), (0.9, 1.1))
                        names[k], srgb[k] = "dark", c
                        d_[k] = tuple(max(v, 1e-3) ** gam for v in c)
            st.setdefault("dark", []).append(dark)
            st["extreme"].append(ex)
            st["names"].append(names)
            st["col"].append([[round(float(v), 3) for v in c] for c in srgb])
            diff.append(d_)
            rough.append(r_)
        st["rough"] = rough
        st["dark"] = st["dark"][-n:]
        mats = [env.scene[f"obj{i}_visual"] for i in range(nv)] + [env.scene[f"basket{j}_visual"] for j in range(cb.N_BASKET)]
        col_t = torch.tensor(diff, device=dev).permute(1, 0, 2).contiguous()  # (materials, n, 3)
        rough_t = torch.tensor(rough, device=dev).permute(1, 0).contiguous()  # (materials, n)
        rc = env.sim.render_context
        rc.write_visual_materials(mats, {"color": col_t}, ids)
        try:
            rc.write_visual_materials(mats, {"roughness": rough_t}, ids)
        except ValueError:
            rc.write_visual_materials(mats, {"roughness": rough_t.unsqueeze(-1)}, ids)
        # table: black velvet (render diffuse 0.002-0.025, slight tint) or, P_DESK of the cycles, another colour
        st["desk"], st["desk_kind"] = [], []
        for e in range(n):
            if rng.random() < (P_DESK if not st["dark"][e] else 0.1):
                st["desk"].append(desk_colour(rng))
                st["desk_kind"].append("other")
            else:
                v = rng.uniform(0.002, 0.025)
                st["desk"].append(tuple(v * rng.uniform(0.85, 1.15) for _ in range(3)))
                st["desk_kind"].append("black")
        if "desk_visual" in env.scene.keys():
            rc.write_visual_materials([env.scene["desk_visual"]], {"color": torch.tensor(st["desk"], device=dev).unsqueeze(0)}, ids)
        st["desk"] = [[round(v, 4) for v in c] for c in st["desk"]]
        # ---- distractor props on the table (the clutter reset put them elsewhere)
        for e in range(n):
            for ci, x, y, h, yaw in plans[e][2]:
                pose = torch.tensor([[x, y, cb.TABLE_TOP, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]], device=dev)
                pose[:, :3] += origins[e]
                env.scene[f"clutter{ci}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids[e:e + 1])
        # ---- colour calibration plate (P_PLATE of the envs): anywhere in the object region, not under a basket
        st["plate"] = [None] * n
        if "calib_plate" in env.scene.keys():
            pose = torch.zeros((n, 7), device=dev)
            hw = PLATE_WH[0] / 2
            for e in range(n):
                pose[e, :3] = torch.tensor((2.5, -2.5, -6.0))
                pose[e, 6] = 1.0
                if rng.random() >= P_PLATE:
                    continue
                bk = [b for b in plans[e][0] if b is not None]
                x0, x1, y0, y1 = st["region"]
                for _ in range(30):
                    x, y = rng.uniform(x0 - 0.05, x1 + 0.05), rng.uniform(y0 - 0.03, y1 + 0.03)
                    yaw = rng.uniform(-math.pi, math.pi)
                    fp = ("b", x, y, hw, hw, yaw)
                    if not st["view_ok"](x, y, m=0.0):
                        continue
                    if any(overlap(fp, P._basket_fp(b["x"], b["y"], b["yaw"], b["mode"]), -0.03) for b in bk):
                        continue
                    pose[e, :3] = torch.tensor((x, y, cb.TABLE_TOP + 0.0003))
                    pose[e, 3:] = torch.tensor(qz(yaw))
                    st["plate"][e] = {"x": round(x, 4), "y": round(y, 4), "yaw_deg": round(math.degrees(yaw), 1)}
                    break
            pose[:, :3] += origins
            env.scene["calib_plate"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene["calib_plate"].write_root_velocity_to_sim_index(root_velocity=zeros6, env_ids=ids)
        # ---- Fin-Ray parts: dark matte, per env (both arms alike) slight shade / tint / roughness change
        st["grip"] = [{"type": "finray" if st["finray"] else "stock"} for _ in range(n)]
        if st["finray_mats"]:
            col, rgh = [], []
            for e in range(n):
                v = rng.uniform(0.006, 0.03)
                c = [v * rng.uniform(0.9, 1.1) for _ in range(3)]
                r_ = rng.uniform(0.45, 0.9)
                col.append(c)
                rgh.append(r_)
                st["grip"][e].update(rgb=[round(x, 4) for x in c], roughness=round(r_, 2))
            k = len(st["finray_mats"])
            ct = torch.tensor(col, device=dev).unsqueeze(0).expand(k, -1, -1).contiguous()
            rt = torch.tensor(rgh, device=dev).unsqueeze(0).expand(k, -1).contiguous()
            rc.write_visual_materials(st["finray_mats"], {"color": ct}, ids)
            try:
                rc.write_visual_materials(st["finray_mats"], {"roughness": rt}, ids)
            except ValueError:
                rc.write_visual_materials(st["finray_mats"], {"roughness": rt.unsqueeze(-1)}, ids)
        # ---- top camera pose: nominal D435 pose + U(+-3 cm) + U(+-3 deg)
        from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_from_matrix, quat_mul

        eye, f, r, up = (v.to(dev) for v in st["basis"])
        rot = torch.stack((r, -up, f), 1)
        q0 = quat_from_matrix(rot.unsqueeze(0)).expand(n, -1)
        er = torch.empty(n, 3, device=dev).uniform_(-math.radians(CAM_ROT), math.radians(CAM_ROT))
        q = quat_mul(quat_from_euler_xyz(er[:, 0], er[:, 1], er[:, 2]), q0)
        dp = torch.empty(n, 3, device=dev).uniform_(-CAM_POS, CAM_POS)
        pos = eye.unsqueeze(0) + dp
        st["cam_jit"] = (dp.cpu().numpy(), torch.rad2deg(er).cpu().numpy())
        env.scene.sensors["top_cam"].set_world_poses(origins + pos, q, env_ids=ids, convention="ros")
        st["top_pose"] = (pos.cpu().numpy(), matrix_from_quat(q).cpu().numpy())
        # ---- appearance aug, wrist lens per cycle
        R = st["R"]
        st["top_aug"].reset(ids)
        st["wr_aug"].reset(torch.arange(2 * n, device=dev))
        st["lens"] = (R._u((2 * n,), R.WRIST_DFOV - R.WRIST_DFOV_J, R.WRIST_DFOV + R.WRIST_DFOV_J, dev),
                      R._u((2 * n,), -0.08, 0.0, dev), R._u((2 * n, 2), -2.0, 2.0, dev))
        st["grid"] = R.wrist_grid(2 * n, dev, *st["lens"], out_wh=(640, 480))
        # ---- per-image camera / optics variables (drawn per cycle, logged in the sidecar)
        def jq():
            return rng.randint(75, 95) if rng.random() < 0.7 else rng.randint(40, 74)

        st["q_top"] = [jq() for _ in range(n)]
        st["q_wr"] = [jq() for _ in range(2 * n)]
        # top intrinsics: render fx = FX_RENDER; output fx = FX_REAL * U(0.95, 1.05), principal point +-10 px
        st["zoom"] = [FX_REAL * rng.uniform(0.95, 1.05) / st["fx"] for _ in range(n)]
        st["pp"] = [(rng.uniform(-10, 10), rng.uniform(-10, 10)) for _ in range(n)]
        st["fx_out"] = [z * st["fx"] for z in st["zoom"]]

        def optic():
            return {"vignette": round(rng.uniform(0.0, 0.45), 3), "chroma_ab": round(rng.uniform(0.0, 0.004), 5),
                    "gamma": round(math.exp(rng.uniform(math.log(0.8), math.log(GAMMA_MAX))), 3),
                    "overexpose": rng.random() < 0.08}

        st["opt_top"] = [optic() for _ in range(n)]
        st["opt_wr"] = [optic() for _ in range(2 * n)]
        # ---- arm viewpoints
        st["plans"] = plans
        st["bases"] = bases
        st["targets"] = [view_targets(e) for e in range(n)]
        st["roll"] = torch.empty(n, 2, device=dev).uniform_(-1.2, 1.2)
        st["grip_act"] = torch.where(torch.rand(n, 2, device=dev) < 0.5, -1.0, 1.0)
        st["val"] = st["cycle"] % VAL_EVERY == VAL_EVERY - 1

    def view_targets(e):
        """Two viewpoints per arm: (eye xyz, look xyz) in the env frame."""
        cb = st["cb"]
        baskets, objs = st["plans"][e][:2]
        pts = [(p["x"], p["y"], p["z"] + 0.02) for p in objs if p is not None]
        pts += [(b["x"], b["y"], cb.TABLE_TOP + 0.02) for b in baskets if b is not None]
        x0, x1, y0, y1 = st["planner"].region
        out = []
        for a in range(2):
            bx, by = st["bases"][e][a]
            seq = []
            for _ in range(2):
                best = None
                for _try in range(20):
                    if pts and rng.random() < 0.8:
                        lx, ly, lz = rng.choice(pts)
                    else:
                        lx, ly, lz = rng.uniform(x0, x1), rng.uniform(y0, y1), cb.TABLE_TOP
                    hd = math.atan2(by - ly, bx - lx) + rng.uniform(-1.2, 1.2)
                    el = math.radians(rng.uniform(30, 82))
                    dist = rng.uniform(0.10, 0.30)
                    ex = lx + dist * math.cos(el) * math.cos(hd)
                    ey = ly + dist * math.cos(el) * math.sin(hd)
                    ez = lz + dist * math.sin(el)
                    if ez < cb.TABLE_TOP + 0.07 or ez > 0.42:
                        continue
                    if math.hypot(ex - bx, ey - by) > 0.30 or math.hypot(ex - bx, ey - by) < 0.08:
                        continue
                    best = ((ex, ey, ez), (lx, ly, lz))
                    break
                if best is None:
                    fwd = 1.0 if a == 0 else -1.0
                    best = ((bx + 0.12 * fwd, by, 0.22), (bx + 0.25 * fwd, by + rng.uniform(-0.15, 0.15), cb.TABLE_TOP))
                seq.append(best)
            out.append(seq)
        return out

    # ------------------------------------------------------------ arm actions
    def arm_actions(env):
        n, dev = st["n"], st["dev"]
        k = 0 if st["t"] < SWITCH else 1
        acts = []
        for a in range(2):
            eye = torch.tensor([st["targets"][e][a][k][0] for e in range(n)], device=dev)
            look = torch.tensor([st["targets"][e][a][k][1] for e in range(n)], device=dev)
            d = F.normalize(look - eye, dim=-1)
            act, err = st["ik"][a](eye, d, st["roll"][:, a], gain=0.5, point_weight=0.05)
            if st["t"] in (SWITCH - 1, T_CYC - 1):
                st.setdefault("ik_err", []).append(float(err[st["arms_on"][:, a]].median()) if bool(st["arms_on"][:, a].any()) else 0.0)
            grip = st["grip_act"][:, a:a + 1]
            acts.append(torch.cat((act, grip), -1) * st["arms_on"][:, a:a + 1].float())
        return torch.cat(acts, -1)

    # ------------------------------------------------------------ capture helpers
    def objects_state(env):
        cb = st["cb"]
        o = env.scene.env_origins
        nv = st["nv"]
        pos = torch.stack([env.scene[f"obj{i}"].data.root_pos_w.torch - o for i in range(nv)] +
                          [env.scene[f"basket{j}"].data.root_pos_w.torch - o for j in range(cb.N_BASKET)], 1)
        quat = torch.stack([env.scene[f"obj{i}"].data.root_quat_w.torch for i in range(nv)] +
                           [env.scene[f"basket{j}"].data.root_quat_w.torch for j in range(cb.N_BASKET)], 1)
        vel = torch.stack([env.scene[f"obj{i}"].data.root_lin_vel_w.torch for i in range(nv)] +
                          [torch.zeros_like(o) for _ in range(cb.N_BASKET)], 1)
        x, y = quat[..., 0], quat[..., 1]
        tilt = torch.rad2deg(torch.acos((1 - 2 * (x * x + y * y)).clamp(-1, 1)))
        return pos.cpu().numpy(), quat.cpu().numpy(), tilt.cpu().numpy(), torch.linalg.vector_norm(vel, dim=-1).cpu().numpy()

    def object_records(e, S):
        cb = st["cb"]
        pos, quat, tilt, speed = S
        baskets, objs = st["plans"][e][:2]
        nv = st["nv"]
        rec = []
        for k in range(nv + cb.N_BASKET):
            vessel = k < nv
            plan = objs[k] if vessel else baskets[k - nv]
            if plan is None:
                continue
            kind = ("cup", "bowl")[st["kinds"][k]] if vessel else "basket"
            t = float(tilt[e, k])
            pose = "upright" if t < UPRIGHT_DEG else ("upside_down" if t > UPSIDE_DEG else "lying")
            name = f"{kind}_{pose}"
            col = st["col"][e][k]
            rec.append({
                "id": int(k + 2), "obj": f"obj{k}" if vessel else f"basket{k - nv}", "kind": kind, "pose": pose,
                "class": CLASSES.index(name), "class_name": name, "tilt_deg": round(t, 1),
                "colour": st["names"][e][k], "colour_srgb": col,
                "roughness": round(float(st["rough"][e][k]), 2),
                "pos": [round(float(v), 4) for v in pos[e, k]], "quat_xyzw": [round(float(v), 4) for v in quat[e, k]],
                "planned_pose": plan.get("pose") if vessel else {"up": "upright", "inv": "upside_down", "lie": "lying"}[plan["mode"]],
                "planned_tilt_deg": round(math.degrees(plan["tilt"]), 1) if vessel and "tilt" in plan else None,
                "in_bowl": (f"obj{plan['in_bowl']}" if plan.get("in_bowl") is not None else None) if vessel else None,
                "facing_camera": bool(plan.get("facing")) if vessel else None,
                "stack_level": int(plan["level"]) if vessel else 0,
                "stacked_on": (f"obj{plan['on']}" if plan.get("on") is not None else None) if vessel else None,
                "in_basket": (f"basket{plan['basket']}" if plan["basket"] is not None else None) if vessel else None,
                "speed": round(float(speed[e, k]), 3), "ambiguous": vessel and (30 < t < 60 or 120 < t < 150),
            })
            rec[-1].update(pose3d(pos[e, k], quat[e, k], kind))
        return rec

    def pose3d(p, q, kind):
        """Exact 3-D pose features (env frame, m): vessels axis (bottom -> opening, unit), bottom_centre (outside of
        the closed bottom = body origin), rim_centre (centre of the opening circle); baskets yaw (deg, of the long
        side = body x, mod 180), up axis and the 4 outer top-rim corners in body order (+x+y, +x-y, -x-y, -x+y)."""
        cb = st["cb"]
        x, y, z, w = (float(v) for v in q)
        Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                       [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        p = np.asarray(p, float)
        r4 = lambda v: [round(float(c), 5) for c in v]  # noqa: E731
        if kind != "basket":
            g = cb.GEO[0 if kind == "cup" else 1]
            ax = Rm[:, 2]
            return {"axis": r4(ax), "bottom_centre": r4(p), "rim_centre": r4(p + ax * g["rim"]),
                    "r_top": g["r_top"], "r_bot": g["r_bot"], "height": round(g["rim"], 5)}
        hu, hv = cb.IN_L / 2 + cb.B_WALL, cb.IN_W / 2 + cb.B_WALL
        loc = np.array([[hu, hv, cb.B_WALL_H], [hu, -hv, cb.B_WALL_H], [-hu, -hv, cb.B_WALL_H], [-hu, hv, cb.B_WALL_H]])
        xa = Rm[:, 0]
        return {"yaw_deg": round(math.degrees(math.atan2(xa[1], xa[0])) % 180.0, 2), "axis": r4(Rm[:, 2]),
                "rim_corners": [r4(p + Rm @ c) for c in loc], "size_outer": [2 * hu, 2 * hv, cb.B_WALL_H]}

    def save(split, name, jpg: bytes, mask: np.ndarray, meta: dict):
        def _w():
            from PIL import Image

            with open(os.path.join(out, "images", split, name + ".jpg"), "wb") as fh:
                fh.write(jpg)
            Image.fromarray(mask).save(os.path.join(out, "masks", split, name + ".png"), compress_level=1)
            with open(os.path.join(out, "meta", split, name + ".json"), "w") as fh:
                json.dump(meta, fh)

        st["pending"].append(pool.submit(_w))

    def seg_map(cam_name):
        cam = st["env"].scene.sensors[cam_name]
        rgb = cam.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3]
        seg = cam.data.output["semantic_segmentation"]
        seg = (seg.torch if hasattr(seg, "torch") else seg)[..., 0].long()
        lut = st["lut"][cam_name]
        lab = lut[seg.clamp(0, len(lut) - 1)]
        return rgb, lab

    def auto_exposure(x, lo, hi, over):
        """Camera auto exposure: scale each image (n, H, W, 3 in [0, 1]) so its mean lands in U(lo, hi) / 255 (gain
        0.4-4, highlights clip); ``over`` images (8 %) aim at 150-200 (over-exposed). The real D435 frames (auto
        exposure) average ~90 / 255; raw renders of the black cloth scene average ~45. Returns (x, gain)."""
        m = x.mean((1, 2, 3)).clamp(min=1e-3)
        t = torch.empty_like(m).uniform_(lo / 255.0, hi / 255.0)
        t = torch.where(over, torch.empty_like(m).uniform_(150 / 255.0, 200 / 255.0), t)
        g = (t / m).clamp(GAIN_MIN, 2.2)  # capped: a black cloth scene must stay dark (real AE is driven by the bright room)
        return (x * g.view(-1, 1, 1, 1)).clamp(0, 1), g

    def optics(x, opts):
        """Vignetting (1 - a r^2), lateral chromatic aberration (R / B scaled about the centre by 1 +- c), gamma."""
        n, h, w, _ = x.shape
        dev = x.device
        a = torch.tensor([o["vignette"] for o in opts], device=dev).view(-1, 1, 1, 1)
        c = torch.tensor([o["chroma_ab"] for o in opts], device=dev)
        gm = torch.tensor([o["gamma"] for o in opts], device=dev).view(-1, 1, 1, 1)
        ys = torch.linspace(-1, 1, h, device=dev).view(1, h, 1, 1)
        xs = torch.linspace(-1, 1, w, device=dev).view(1, 1, w, 1)
        x = x * (1 - a * (xs * xs + ys * ys) / 2)
        xc = x.permute(0, 3, 1, 2)
        out = [xc[:, 1:2]]
        for ch, sgn in ((0, 1.0), (2, -1.0)):
            th = torch.zeros(n, 2, 3, device=dev)
            th[:, 0, 0] = th[:, 1, 1] = 1 + sgn * c
            g = F.affine_grid(th, (n, 1, h, w), align_corners=False)
            out.insert(ch if ch == 0 else 2, F.grid_sample(xc[:, ch:ch + 1], g, padding_mode="border", align_corners=False))
        x = torch.cat(out, 1).permute(0, 2, 3, 1)
        return x.clamp(0, 1) ** gm

    def intrinsics_warp(rgb, lab):
        """Top render (fx = FX_RENDER, centred) -> output with fx_out and principal point offset: bilinear rgb,
        nearest instance map."""
        n, h, w, _ = rgb.shape
        dev = rgb.device
        z = torch.tensor(st["zoom"], device=dev).view(-1, 1, 1)
        pp = torch.tensor(st["pp"], device=dev)
        v, u = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
        us = (u.unsqueeze(0) - w / 2 - pp[:, 0].view(-1, 1, 1)) / z + w / 2
        vs = (v.unsqueeze(0) - h / 2 - pp[:, 1].view(-1, 1, 1)) / z + h / 2
        g = torch.stack((us / w * 2 - 1, vs / h * 2 - 1), -1)
        x = F.grid_sample(rgb.permute(0, 3, 1, 2).float(), g, mode="bilinear", padding_mode="border", align_corners=False)
        y = F.grid_sample(lab[:, None].float(), g, mode="nearest", padding_mode="border", align_corners=False)[:, 0]
        return x.permute(0, 2, 3, 1), y.to(torch.uint8)

    def aug_log(aug, i, opt, gain):
        sh = aug.shadow[i]
        return {"expo": round(float(aug.expo[i]), 3), "cast_rgb": [round(float(v), 3) for v in aug.cast[i]],
                "offset": round(float(aug.off[i]), 3), "gradient": [round(float(v), 3) for v in aug.grad[i]],
                "noise": round(float(aug.noise[i]), 4), "defocus": round(float(aug.blur[i]), 3),
                "hue_rad": round(float(aug.hue[i]), 3), "tex": round(float(aug.tex_a[i]), 3),
                "shadows": int((sh[:, 4] > 0).sum()), "shadow_max": round(float(sh[:, 4].max()), 3),
                "motion_blur_px": [round(float(v), 2) for v in aug.mb[i]] if aug.motion_blur else None,
                "ae_gain": round(float(gain), 3), **opt}

    def counts(lab):
        return torch.stack([(lab == k).flatten(1).sum(-1) for k in range(2 + st["nv"] + 3)], 1).cpu().numpy()

    def capture_top(env, S):
        n = st["n"]
        rgb, lab = seg_map("top_cam")
        x, lab = intrinsics_warp(rgb, lab)
        x = st["top_aug"](x / 255.0)
        x = optics(x, st["opt_top"])
        gain = torch.ones(n, device=x.device)
        if AE:
            x, gain = auto_exposure(x, *AE_TOP, torch.tensor([o["overexpose"] for o in st["opt_top"]], device=x.device))
        img = (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2)
        jp = [encode_jpeg(img[e], quality=st["q_top"][e]) for e in range(n)]
        cnt = counts(lab)
        labs = lab.cpu().numpy()
        pos, R_ = st["top_pose"]
        split = "val" if st["val"] else "train"
        W, H = st["topW"], st["topH"]
        for e in range(n):
            fx = st["fx_out"][e]
            cx, cy = W / 2 + st["pp"][e][0], H / 2 + st["pp"][e][1]
            recs = object_records(e, S)
            for r_ in recs:
                r_["visible_px"] = int(cnt[e, r_["id"]])
            if not any(r_["visible_px"] >= MIN_PX for r_ in recs) and rng.random() > P_EMPTY:
                continue
            name = f"top_{tag}_{st['cycle']:05d}_{e:03d}"
            meta = {"image": name, "view": "top", "w": W, "h": H, "K": [[fx, 0, cx], [0, fx, cy], [0, 0, 1]],
                    "cam_pos": [round(float(v), 4) for v in pos[e]], "cam_R": np.round(R_[e], 5).tolist(),
                    "cam_R_note": "columns = camera x right, y down, z forward (ROS) in the env frame; env frame z up, table top z=%.3f" % st["cb"].TABLE_TOP,
                    "cam_jitter": {"dpos_m": np.round(st["cam_jit"][0][e], 4).tolist(), "drot_deg": np.round(st["cam_jit"][1][e], 2).tolist()},
                    "aug": aug_log(st["top_aug"], e, st["opt_top"][e], gain[e]),
                    "rotated180_like_real": True, "jpeg_q": st["q_top"][e], "extreme_colours": st["extreme"][e], "desk_rgb": st["desk"][e], "desk_kind": st["desk_kind"][e],
                    "arms": [bool(v) for v in st["arms_on"][e].tolist()], "cycle": st["cycle"], "env": e, "tag": tag,
                    "gripper": st["grip"][e], "calib_plate": st["plate"][e], "dark_scene": st["dark"][e],
                    "objects": recs}
            save(split, name, jp[e].cpu().numpy().tobytes(), labs[e], meta)
            st["top"] += 1
            for r_ in recs:
                if r_["visible_px"] >= MIN_PX:
                    st["cls"][0, r_["class"]] += 1

    def capture_wrist(env, S, k_cap):
        n, dev = st["n"], st["dev"]
        R = st["R"]
        rgbs, labs = [], []
        for name in ("wrist_left", "wrist_right"):
            rgb, lab = seg_map(name)
            rgbs.append(rgb)
            labs.append(lab)
        rgb = torch.stack(rgbs, 1).reshape(2 * n, *rgbs[0].shape[1:])
        lab = torch.stack(labs, 1).reshape(2 * n, *labs[0].shape[1:])
        g = st["grid"]
        x = F.grid_sample(rgb.permute(0, 3, 1, 2).float() / 255.0, g, mode="bilinear", padding_mode="border", align_corners=False)
        y = F.grid_sample(lab[:, None].float(), g, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].to(torch.uint8)
        x = st["wr_aug"](x.permute(0, 2, 3, 1))
        x = optics(x, st["opt_wr"])
        gain = torch.ones(2 * n, device=x.device)
        if AE:
            x, gain = auto_exposure(x, *AE_WR, torch.tensor([o["overexpose"] for o in st["opt_wr"]], device=x.device))
        img = (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2)
        jp = [encode_jpeg(img[i], quality=st["q_wr"][i]) for i in range(2 * n)]
        cnt = counts(y)
        ys = y.cpu().numpy()
        split = "val" if st["val"] else "train"
        cams = [env.scene.sensors[nm] for nm in ("wrist_left", "wrist_right")]
        from isaaclab.utils.math import matrix_from_quat

        cpos = [(c.data.pos_w.torch if hasattr(c.data.pos_w, "torch") else c.data.pos_w) - env.scene.env_origins for c in cams]
        cq = [c.data.quat_w_ros.torch if hasattr(c.data.quat_w_ros, "torch") else c.data.quat_w_ros for c in cams]
        cpos = [p.cpu().numpy() for p in cpos]
        cR = [matrix_from_quat(q).cpu().numpy() for q in cq]
        dfov, k1, pp = (t.cpu().numpy() for t in st["lens"])
        for e in range(n):
            recs0 = object_records(e, S)
            for a in range(2):
                if not bool(st["arms_on"][e, a]):
                    continue
                i = 2 * e + a
                recs = [dict(r_, visible_px=int(cnt[i, r_["id"]])) for r_ in recs0]
                if not any(r_["visible_px"] >= MIN_PX for r_ in recs) and rng.random() > P_EMPTY:
                    continue
                side = "LR"[a]
                name = f"wrist_{tag}_{st['cycle']:05d}_{e:03d}_{side}{k_cap}"
                meta = {"image": name, "view": "wrist", "arm": side, "w": 640, "h": 480,
                        "lens": {"model": "OV9732 sim: pinhole 96 deg HFOV render remapped to diagonal FOV dfov with "
                                          "division-model distortion k1 (r_u = r_d / (1 + k1 r_d^2)), principal point offset pp "
                                          "(px of a 128-wide image, scaled x5)", "dfov_deg": round(float(dfov[i]), 2),
                                 "k1": round(float(k1[i]), 4), "pp": [round(float(v), 3) for v in pp[i]],
                                 "pp_scale": 640 / R.WRIST_OUT_W, "out_wh": [640, 480],
                                 "project": "ROS cam frame (x right, y down, z fwd): r_u=(X/Z,Y/Z); r_d solves r_u=r_d/(1+k1 r_d^2); "
                                            "T=tan(dfov/2); rc=2T/(1+sqrt(1-4T^2 k1)); f=hypot(320,240)/rc; "
                                            "u=320+pp_scale*pp0+f*x_d, v=240+pp_scale*pp1+f*y_d"},
                        "cam_pos": [round(float(v), 4) for v in cpos[a][e]], "cam_R": np.round(cR[a][e], 5).tolist(),
                        "aug": aug_log(st["wr_aug"], i, st["opt_wr"][i], gain[i]),
                        "jpeg_q": st["q_wr"][i], "extreme_colours": st["extreme"][e], "desk_rgb": st["desk"][e], "desk_kind": st["desk_kind"][e],
                        "arms": [bool(v) for v in st["arms_on"][e].tolist()], "cycle": st["cycle"], "env": e, "tag": tag,
                        "gripper": st["grip"][e], "calib_plate": st["plate"][e], "dark_scene": st["dark"][e],
                        "grip_cmd": float(st["grip_act"][e, a]), "objects": recs}
                save(split, name, jp[i].cpu().numpy().tobytes(), ys[i], meta)
                st["wr"] += 1
                for r_ in recs:
                    if r_["visible_px"] >= MIN_PX:
                        st["cls"][1, r_["class"]] += 1

    def finish():
        for p in st["pending"]:
            p.result()
        st["pending"] = []

    # ------------------------------------------------------------ the patched step
    def step(self, actions):
        env = self.unwrapped
        if "cb" not in st:
            st["env"] = env
            setup(env)
            st["t0"] = time.time()
        if st["t"] == 0:
            new_cycle(env)
        a = arm_actions(env)
        result = inner_step(self, a)
        st["t"] += 1
        if st["t"] in WR_AT or st["t"] == T_CYC:
            S = objects_state(env)
            if st["t"] in WR_AT:
                capture_wrist(env, S, WR_AT.index(st["t"]))
            if st["t"] == T_CYC:
                capture_top(env, S)
        if st["t"] >= T_CYC:
            st["t"] = 0
            st["cycle"] += 1
            st["pending"] = [p for p in st["pending"] if not p.done()]
            el = time.time() - st["t0"]
            err = st.pop("ik_err", [])
            print(f"WX_DET cycle {st['cycle']} top={st['top']} wrist={st['wr']} {el:.0f}s "
                  f"({st['top'] / max(el, 1e-6):.2f} top/s, {st['wr'] / max(el, 1e-6):.2f} wrist/s) ik_err={np.round(err, 3).tolist()}", flush=True)
            if st["cycle"] % 10 == 0 or (st["top"] >= TOP_N and st["wr"] >= WR_N) or st["cycle"] >= MAX_CYC:
                print("WX_DET classes top " + json.dumps(dict(zip(CLASSES, st["cls"][0].tolist()))), flush=True)
                print("WX_DET classes wrist " + json.dumps(dict(zip(CLASSES, st["cls"][1].tolist()))), flush=True)
            if (st["top"] >= TOP_N and st["wr"] >= WR_N) or st["cycle"] >= MAX_CYC:
                finish()
                print(f"WX_DET_DONE top={st['top']} wrist={st['wr']} cycles={st['cycle']} {time.time() - st['t0']:.0f}s", flush=True)
                os._exit(0)
        return result

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]
