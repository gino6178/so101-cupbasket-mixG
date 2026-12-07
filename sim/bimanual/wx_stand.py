"""D435 top-camera stand: one 3030 aluminium post (740 mm) on a T foot, with a 3D-printed bracket whose stop tab sits
on the post's top end (repeatable height without measuring).

Single source of truth for the stand geometry, shared by
  * the Isaac scene (``wx_env.WristSceneCfg`` adds the parts as visual-only cuboids when ``WX_STAND=1``), and
  * the CAD script (``cad/stand_cad.py``: STEP / STL of the printed bracket and of the whole assembly).

Pure python (``math`` only) so the CAD venv can import it without torch / Isaac Lab.

Frame: the env frame of the CupBasket task. x = left arm base (x = -0.07) -> right arm base (x = +0.41), y across the
basket row, z up, table top at z = TABLE_TOP.

Poses (``POSES``; WX_TOP_POSE=D435 -> "front", D435G -> "g", D435S -> "side"):
  front  (default, 11/17) the pose-G view (looking along +y over the basket row, the arms on the left / right of the
         image) pulled in to the closest distance that still sees the whole working volume with 3 deg to spare on
         every edge: x -0.12..0.46, y +-0.38, up to 20 cm over the table (the oracle's carry height ZMAX). Lens
         (0.17, -0.79), 76.5 cm over the table, 43.7 deg down at (0.17, 0.01); post 0.87 m in front of the arms' line.
         A new view: the segmenter and the student are retrained for it.
  g      exactly the C920 pose G that g2 / segnet_G were trained with: lens (0.17, -0.95), 76.8 cm. The D435 RGB view
         (69 deg) is within the training's focal randomisation (+-3 %) of the C920 (70.4 deg): g2 runs unchanged
         (43/64 = 67.2 % vs 62.5 % with the C920, 11/17).
  side   behind the left arm (lens (-0.28, 0), 72.7 cm, 60 deg down): ~85 cm long, but a different view (needs the
         segmenter and the student retrained).

Bracket (one printed part, 60 mm wide; printed lying on its side, no supports):
  stop tab     4 mm plate over the post's top end + two cheeks 12 mm down the post's sides (centres it on the profile)
  clamp plate  50 x 6 mm on the post's front face (toward the arms), from 70 mm below the post top (2 x M6 into T-nuts
               in the front slot, 15 / 55 mm below the top) up to the arm if the arm sits higher
  arm          horizontal, from the clamp plate to the platform
  platform     60 x 32 x 8 mm, tilted with the camera; the D435 rests on it
  back plate   60 x 4 mm behind the D435, 33 mm tall (platform bottom -> camera top): 2 x M3 x 6 into the D435's two rear
               M3 threads (11/19, replaces the 1/4-20 tripod screw; thread depth 3 mm max -> 2 mm engaged, 0.4 N m)
Post: 3030 x 740 mm on the foot: 3030 x 300 mm across the heading + 3030 x 150 mm toward the arms.
"""

from __future__ import annotations

import math
import os

TABLE_TOP = 0.032  # env_cfg.TABLE_TOP (kept literal: no Isaac import here)

POST = 0.030
POST_L = float(os.environ.get("WX_STAND_POST_L", 0.740))
FOOT_X_L = 0.300  # the bar across the heading (along y for the default pose)
FOOT_Y_L = 0.150  # the bar toward the workspace (along the heading)
CAM_SIZE = (0.090, 0.025, 0.025)  # D435 body (along image-right, forward, image-up)
CAM_FRONT_GAP = 0.001  # eye -> D435 front glass
BRACKET_W = 0.060  # every printed section (the back plate needs 45 mm hole pitch + 7.5 mm per side)
PLAT = (BRACKET_W, 0.032, 0.008)  # platform (right, forward, up)
BACK_T = 0.004  # back plate behind the D435 (M3 x 6: 4 mm plate + 2 mm into the camera's 3 mm-deep thread)
D435_M3_PITCH = float(os.environ.get("WX_D435_M3_PITCH", 0.045))  # the two rear M3 threads, centre to centre
D435_M3_DU = float(os.environ.get("WX_D435_M3_DU", 0.0))  # their height above the D435's mid-plane
ARM_LEN = 0.028  # clear length between the clamp plate and the platform's rear edge
ARM_W, ARM_H = BRACKET_W, 0.022
PLATE = (BRACKET_W, 0.006, 0.070)  # clamp plate (right, toward the camera, up)
M6_PITCH = 0.040  # the plate's two M6 holes
CAP_T = 0.004  # stop tab thickness (rests on the post's top end)
CHEEK_H, CHEEK_CLR = 0.012, 0.0002  # side cheeks hugging the post below the tab (0.2 mm clearance per side)
CHEEK_T = PLATE[0] / 2 - POST / 2 - CHEEK_CLR  # cheeks fill out to the bracket's full 50 mm width (prints flat)

PLATE_DROP = 0.070  # the clamp plate reaches this far below the post top
M6_Z = (0.015, 0.055)  # M6 holes below the post top

POSES = {
    "front": ((0.17, -0.79, TABLE_TOP + 0.765), (0.17, 0.01, TABLE_TOP)),
    "g": ((0.17, -0.95, 0.80), (0.17, 0.0, 0.02)),  # = wx_real.TOP_POSES["G"]
    "side": ((-0.28, 0.0, TABLE_TOP + 0.7267), (0.14, 0.0, TABLE_TOP)),
}
D435_POSE = POSES[os.environ.get("WX_STAND_POSE", "front")]


# ---------------------------------------------------------------- small vector helpers


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _add(*vs):
    return tuple(sum(c) for c in zip(*vs))


def _mul(v, s):
    return tuple(x * s for x in v)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(v):
    n = math.sqrt(_dot(v, v))
    return tuple(x / n for x in v)


def quat_from_axes(ax, ay, az):
    """(w, x, y, z) of the rotation whose columns are the local x / y / z axes."""
    m = ((ax[0], ay[0], az[0]), (ax[1], ay[1], az[1]), (ax[2], ay[2], az[2]))
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)


def _rotate(q, v):
    w, x, y, z = q
    # v' = v + 2w (u x v) + 2 u x (u x v), u = (x, y, z)
    u = (x, y, z)
    t = _mul(_cross(u, v), 2.0)
    return _add(v, _mul(t, w), _cross(u, t))


# ---------------------------------------------------------------- layout


def layout(eye, look) -> dict:
    """Stand geometry for a camera at ``eye`` looking at ``look`` (env frame, m). Returns frames, key numbers and the
    list of parts ``(name, centre, quat_wxyz, size_local, rgb, on_camera_side)``; every part is a box in its own local
    axes. The post is placed from the camera (behind it along the heading); the stop tab always sits on the post's top
    end and the clamp plate reaches from ``PLATE_DROP`` below it up to the arm."""
    eye, look = tuple(eye), tuple(look)
    f = _norm(_sub(look, eye))  # optical axis
    r = _norm(_cross(f, (0.0, 0.0, 1.0)))  # image right
    u = _cross(r, f)  # image up
    h = _norm((f[0], f[1], 0.0))  # heading on the table
    hr = _norm(_cross(h, (0.0, 0.0, 1.0)))
    z = (0.0, 0.0, 1.0)
    pitch = math.degrees(math.asin(-f[2]))

    cam_c = _add(eye, _mul(f, -(CAM_FRONT_GAP + CAM_SIZE[1] / 2)))
    plat_c = _add(cam_c, _mul(u, -(CAM_SIZE[2] / 2 + PLAT[2] / 2)))
    rear = _add(plat_c, _mul(f, -PLAT[1] / 2), _mul(u, -PLAT[2] / 2))  # platform's rear-bottom edge
    back_h = CAM_SIZE[2] + PLAT[2]  # platform bottom -> camera top
    back_c = _add(cam_c, _mul(f, -(CAM_SIZE[1] / 2 + BACK_T / 2)), _mul(u, CAM_SIZE[2] / 2 - back_h / 2))
    s_rear = _dot(_sub(rear, eye), h)  # along the heading, relative to the eye (negative: behind)
    plate_front = s_rear - ARM_LEN
    post_s = plate_front - PLATE[1] - POST / 2

    def at(s, zz):
        return (eye[0] + h[0] * s, eye[1] + h[1] * s, zz)

    post_xy = at(post_s, 0)[:2]
    arm_z = rear[2] - ARM_H / 2 + 0.004  # arm top 4 mm above the platform's rear edge (fused into the platform)
    arm_s0, arm_s1 = plate_front, s_rear + 0.012
    post_top = TABLE_TOP + POST + POST_L
    plate_z0 = min(post_top - PLATE_DROP, arm_z - ARM_H / 2)
    plate_z1 = max(post_top, arm_z + ARM_H / 2)
    plate_c = at(plate_front - PLATE[1] / 2, (plate_z0 + plate_z1) / 2)
    plate_size = (PLATE[0], PLATE[1], plate_z1 - plate_z0)
    m6_dz = tuple(post_top - d - plate_c[2] for d in M6_Z)  # M6 holes relative to the plate centre
    # stop tab: from the post's back face over the post and the plate, resting on the post's top end
    cap_s0, cap_s1 = post_s - POST / 2, plate_front
    cap_c = at((cap_s0 + cap_s1) / 2, post_top + CAP_T / 2)
    cheek_off = POST / 2 + CHEEK_CLR + CHEEK_T / 2
    cheek_z = post_top - CHEEK_H / 2

    foot_z = TABLE_TOP + POST / 2
    post_c = (post_xy[0], post_xy[1], TABLE_TOP + POST + POST_L / 2)  # post stands on the cross foot bar
    foot_y_s = POST / 2 + FOOT_Y_L / 2

    q_cam = quat_from_axes(r, f, u)
    q_h = quat_from_axes(hr, h, z)
    alu, grey, pla, black = (0.72, 0.73, 0.75), (0.60, 0.61, 0.63), (0.95, 0.45, 0.10), (0.05, 0.05, 0.06)
    parts = [
        ("Post", post_c, q_h, (POST, POST, POST_L), alu, False),
        ("FootX", (post_xy[0], post_xy[1], foot_z), q_h, (FOOT_X_L, POST, POST), grey, False),
        ("FootY", at(post_s + foot_y_s, foot_z), q_h, (POST, FOOT_Y_L, POST), grey, False),
        ("Cap", cap_c, q_h, (PLATE[0], cap_s1 - cap_s0, CAP_T), pla, False),
        ("CheekL", _add(at(post_s, cheek_z), _mul(hr, -cheek_off)), q_h, (CHEEK_T, POST, CHEEK_H), pla, False),
        ("CheekR", _add(at(post_s, cheek_z), _mul(hr, cheek_off)), q_h, (CHEEK_T, POST, CHEEK_H), pla, False),
        ("Plate", plate_c, q_h, plate_size, pla, True),
        ("Arm", at((arm_s0 + arm_s1) / 2, arm_z), q_h, (ARM_W, arm_s1 - arm_s0, ARM_H), pla, True),
        ("Platform", plat_c, q_cam, PLAT, pla, True),
        ("Back", back_c, q_cam, (BRACKET_W, BACK_T, back_h), pla, True),
        ("D435", cam_c, q_cam, CAM_SIZE, black, True),
    ]
    return {
        "eye": eye, "look": look, "f": f, "r": r, "u": u, "h": h, "hr": hr, "pitch_deg": pitch,
        "post_xy": post_xy, "post_top": post_top, "arm_top_over_post_top": arm_z + ARM_H / 2 - post_top,
        "clamp_centre_over_table": arm_z - TABLE_TOP, "lens_over_table": eye[2] - TABLE_TOP,
        "arm_len": arm_s1 - arm_s0, "post_s": post_s, "plate_size": plate_size, "m6_dz": m6_dz, "parts": parts,
        # rear M3 holes in the back plate's local frame (right, forward, up), relative to its centre
        "m3_holes": tuple((sx * D435_M3_PITCH / 2, 0.0, back_h / 2 - CAM_SIZE[2] / 2 + D435_M3_DU) for sx in (-1, 1)),
    }


def inside(part, p, margin: float = 0.0) -> bool:
    """Is point ``p`` inside the (oriented) box ``part`` grown by ``margin``?"""
    _, c, q, size, _, _ = part
    w, x, y, z = q
    d = _rotate((w, -x, -y, -z), _sub(p, c))
    return all(abs(d[i]) <= size[i] / 2 + margin for i in range(3))


def reachable_by_eye(L: dict, part, reach: float = 0.03, n: int = 7) -> bool:
    """Can the top camera, displaced up to ``reach`` per axis (the CALIB placement error), end up inside ``part``?"""
    e = L["eye"]
    g = [-reach + 2 * reach * i / (n - 1) for i in range(n)]
    return any(inside(part, (e[0] + a, e[1] + b, e[2] + c), 0.003) for a in g for b in g for c in g)


if __name__ == "__main__":
    L = layout(*D435_POSE)
    e, lk = L["eye"], L["look"]
    print(f"eye ({e[0]:.3f}, {e[1]:.3f}, {e[2]:.4f})  look ({lk[0]:.3f}, {lk[1]:.3f}, {lk[2]:.3f})  "
          f"lens {L['lens_over_table'] * 1000:.0f} mm over the table, pitch {L['pitch_deg']:.1f} deg")
    print(f"post centre ({L['post_xy'][0]:.3f}, {L['post_xy'][1]:.3f}), top {(L['post_top'] - TABLE_TOP) * 1000:.0f} mm,"
          f" arm top {L['arm_top_over_post_top'] * 1000:+.1f} mm vs the post top, arm {L['arm_len'] * 1000:.0f} mm,"
          f" plate {L['plate_size'][2] * 1000:.0f} mm tall")
    for p in L["parts"]:
        name, c, q, size, _, cam_side = p
        print(f"  {name:8s} c=({c[0]:+.4f},{c[1]:+.4f},{c[2]:+.4f}) size={tuple(round(s * 1000, 1) for s in size)} mm"
              f"{'  [eye can reach it under CALIB]' if reachable_by_eye(L, p) else ''}")
