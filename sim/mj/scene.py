r"""MuJoCo replica of the bimanual cup / bowl -> basket / rack task with the T8 slide stages (fast iteration, 11/22).

    D:\work\so101-carry-rl\.venv\Scripts\python.exe -m sim.mj.scene      (from the repo root) -> renders runs/mj/scene.png

Frames: desk top z = 0 (Isaac: TABLE_TOP 0.032), env x / y as in Isaac. Two SO-101s (sim2real so101_new_calib.xml, stock
jaws, sts3215 position servos) face each other along x: left pan axis at (PAN_X[0], 0) reaching +x, right at
(PAN_X[1], 0) reaching -x. Each arm sits on a carriage with a prismatic joint ``<s>slide`` along env y (|q| <= 0.112,
position servo), the base bottom 104 mm over the desk (V10 stage). Stage parts that reach the desk zone (2020, rail,
end blocks, legs) are visual boxes (no collision); the planner keeps the vessels off them.

Vessels: same geometry as Isaac (``_geo``: 16 tilted wall boxes + 2 floor plates; cup 50/36 x 55 mm, bowl 80/45 x 35
mm), free bodies. Baskets: inside 160 x 110, walls 3 mm x 30 mm, static bodies moved per episode (``model.body_pos``).
Cup rack + TPU sleeve: static, from ``cup_basket_env_cfg._spawn_rack``.
"""

import math
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SO101 = os.environ.get("MJ_SO101", r"D:\work\so101-carry-rl\ext\sim2real\assets\so101\so101_new_calib.xml")
SIDES = ("L", "R")
PAN_X = (-0.0672, 0.4072)  # MuJoCo is the reference (user 11/22: the data comes from MuJoCo); the Isaac
# replay moves its arm roots onto these pan axes (mj_replay: roots -0.0904 / 0.430, i.e. 20.4 / 20.0 mm back)
PAN_Y = (0.0, 0.0)
YAW = (0.0, math.pi)  # reach direction: left +x, right -x
BASE_Z = 0.104 + 0.0024  # base link origin (its bottom is 2.4 mm under the origin) -> bottom 104 mm over the desk
PAN_IN_BASE = 0.0388  # shoulder (pan axis) x in the base frame
SLIDE_MAX = 0.112
ARM_J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIP_J = "gripper"


def geo(r_top, r_bot, h, t=0.0025, floor=0.003, mass=0.008, nseg=16):
    g = dict(r_top=r_top, r_bot=r_bot, h=h, t=t, floor=floor, mass=mass, nseg=nseg)
    g["alpha"] = math.atan2(r_top - r_bot, h)
    g["z0"] = 0.5 * t * math.sin(g["alpha"]) + 0.0005
    g["rim"] = g["z0"] + h
    g["pitch"] = t / math.sin(g["alpha"])
    g["r_in"] = r_top - t / math.cos(g["alpha"])
    return g


_e = lambda n_, d_: float(os.environ.get(n_, d_))  # nvcomp-dims: sizes by env (same names as the Isaac side)
CUP = geo(_e("BITIDY_CB_CUP_RTOP", 0.025), _e("BITIDY_CB_CUP_RBOT", 0.018), _e("BITIDY_CB_CUP_H", 0.055), mass=float(os.environ.get("MJ_CUP_MASS", 0.008)))
BOWL = geo(_e("BITIDY_CB_BOWL_RTOP", 0.040), _e("BITIDY_CB_BOWL_RBOT", 0.0225), _e("BITIDY_CB_BOWL_H", 0.035), mass=0.010)
GEO = (CUP, BOWL)
OBJ_TYPE = (0, 0, 0, 1, 1, 1)  # 3 cups, 3 bowls
OBJ_RGBA = ((0.85, 0.1, 0.1, 1), (0.95, 0.8, 0.1, 1), (0.3, 0.7, 0.95, 1)) * 2
IN_L, IN_W, B_WALL, B_WALL_H, B_FLOOR = _e("BITIDY_CB_IN_L", 0.18), _e("BITIDY_CB_IN_W", 0.12), 0.003, _e("BITIDY_CB_WALL_H", 0.03), 0.003  # real basket (cb3_geo.env)
BASKET_RGBA = ((0.92, 0.92, 0.92, 1), (0.55, 0.35, 0.75, 1), (0.7, 0.72, 0.75, 1))
RACK_XY = (0.17, 0.225)
FRICTION = (1.2, 0.01, 0.001)


def _quat_z(a):
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


def _quat_zy(rz, ry):
    """Rotate about z by rz then about the (new) y by ry (USD RotateZ then RotateY on a local frame)."""
    qz = np.array(_quat_z(rz))
    qy = np.array([math.cos(ry / 2), 0.0, math.sin(ry / 2), 0.0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qy
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _box(body, name, pos, size, quat=(1, 0, 0, 0), rgba=(0.5, 0.5, 0.5, 1), collide=True, friction=FRICTION):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [s / 2 for s in size]
    g.pos = list(pos)
    g.quat = list(quat)
    g.rgba = list(rgba)
    g.friction = list(friction)
    if not collide:
        g.contype = 0
        g.conaffinity = 0
        g.group = 1
    return g


def _vessel(spec, name, g, rgba):
    b = spec.worldbody.add_body()
    b.name = name
    b.pos = [0, 0, 0.5]
    j = b.add_freejoint()
    j.name = name + "_free"
    a, t, h, nseg = g["alpha"], g["t"], g["h"], g["nseg"]
    length = h / math.cos(a)
    rc = 0.5 * (g["r_top"] + g["r_bot"]) - 0.5 * t / math.cos(a)
    width = 2 * g["r_top"] * math.tan(math.pi / nseg) + 0.0005
    for i in range(nseg):
        th = 2 * math.pi * i / nseg
        _box(b, f"{name}_w{i}", (rc * math.cos(th), rc * math.sin(th), g["z0"] + h / 2), (t, width, length),
             _quat_zy(th, a), rgba)
    side = math.sqrt(2) * (g["r_bot"] - 0.001)
    for i, rz in enumerate((0.0, math.pi / 4)):
        _box(b, f"{name}_f{i}", (0, 0, g["floor"] / 2), (side, side, g["floor"]), _quat_z(rz), rgba)
    b.mass = g["mass"]
    b.ipos = [0, 0, h * 0.4]
    r2 = g["r_top"] ** 2
    b.inertia = [g["mass"] * (r2 / 2 + h * h / 12)] * 2 + [g["mass"] * r2]
    b.explicitinertial = True
    return b


def _basket(spec, name, rgba):
    b = spec.worldbody.add_body()
    b.name = name
    gap = 0.001
    hl, hw = IN_L / 2 + B_WALL / 2, IN_W / 2 + B_WALL / 2
    _box(b, name + "_floor", (0, 0, gap + B_FLOOR / 2), (IN_L + 2 * B_WALL, IN_W + 2 * B_WALL, B_FLOOR), rgba=rgba)
    for k, (x, y, sx, sy) in enumerate(((hl, 0, B_WALL, IN_W + 2 * B_WALL), (-hl, 0, B_WALL, IN_W + 2 * B_WALL),
                                        (0, hw, IN_L, B_WALL), (0, -hw, IN_L, B_WALL))):
        _box(b, f"{name}_w{k}", (x, y, gap + B_WALL_H / 2), (sx, sy, B_WALL_H), rgba=rgba)
    return b


def _rack(spec, sleeve=True):
    b = spec.worldbody.add_body()
    b.name = "rack"
    b.pos = [RACK_XY[0], RACK_XY[1], 0]
    grey, black = (0.55, 0.55, 0.55, 1), (0.05, 0.05, 0.05, 1)
    g0, r0, t = 0.001, 0.0265, 0.004
    _box(b, "rack_plate", (-0.010, 0.0, g0 + 0.002), (0.110, 0.100, 0.004), rgba=grey)
    rc = r0 + t / 2
    w = 2 * rc * math.tan(math.radians(5.0)) * 1.2
    for k in range(20):
        th = math.radians(85.0 + 10.0 * k)
        _box(b, f"rack_wall{k}", (rc * math.cos(th), rc * math.sin(th), g0 + 0.054), (t, w, 0.100), _quat_z(th), grey)
    phi = math.atan2(0.0215, 0.030)
    ft = 0.003
    rm, zm = 0.03725 + 0.5 * ft * math.cos(phi), 0.129 - 0.5 * ft * math.sin(phi)
    wf = 2 * 0.0425 * math.tan(math.radians(5.0)) * 1.2
    for k in range(36):
        th = math.radians(5.0 + 10.0 * k)
        _box(b, f"rack_throat{k}", (rc * math.cos(th), rc * math.sin(th), g0 + 0.109), (t, w, 0.010), _quat_z(th), grey)
        _box(b, f"rack_funnel{k}", (rm * math.cos(th), rm * math.sin(th), g0 + zm),
             (ft, wf, math.hypot(0.0215, 0.030) + 0.002), _quat_zy(th, phi), grey)
    if sleeve:  # TPU side sleeve S02: -120..120 deg about +x, r 30.7..33.9 mm, z 4..104
        rs, ts = 0.0323, 0.0032
        ws = 2 * rs * math.tan(math.radians(5.0)) * 1.2
        for k in range(24):
            th = math.radians(-115.0 + 10.0 * k)
            _box(b, f"rack_sleeve{k}", (rs * math.cos(th), rs * math.sin(th), g0 + 0.054), (ts, ws, 0.100), _quat_z(th), black)
    return b


def _stage_visual(body):
    """V10 stage parts near the desk, in the carriage-free stage frame (x reach, y travel, z desk = 0); they collide
    (user 11/22: real hardware), except the T8 nut, which rides on the screw.
    Pan axis at the origin; extents along y are those of the aligned (mirrored right) stages: -0.32 .. +0.40 m in env
    y for both arms; ``body`` yaw flips the right one, so its local y extent is -0.40 .. +0.32."""
    blk = (0.03, 0.03, 0.03, 1)
    alu = (0.6, 0.62, 0.65, 1)
    y0, y1 = -0.32, 0.40
    yc, ly = (y0 + y1) / 2, y1 - y0
    _box(body, body.name + "_2020", (-0.030, yc, 0.038 + 0.010), (0.020, ly - 0.12, 0.020), rgba=alu)
    _box(body, body.name + "_rail", (-0.030, yc, 0.058 + 0.0075), (0.015, 0.300, 0.015), rgba=(0.45, 0.46, 0.48, 1))
    for k, (ya, yb) in enumerate(((y0, y0 + 0.205), (y1 - 0.130, y1))):  # end blocks (motor / KP08) + legs
        _box(body, f"{body.name}_end{k}", (-0.030 + 0.020, (ya + yb) / 2, 0.035), (0.11, yb - ya, 0.07), rgba=blk)
    # T8 x 500 lead screw (V10: y_s 55 -> 25 mm ahead of the pan axis, axis 72 mm over the desk), visual
    g = body.add_geom()
    g.name = body.name + "_t8"
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.size = [0.004, 0.25, 0]
    g.pos = [0.025, 0.0, 0.072]
    g.quat = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0]  # cylinder axis z -> y (travel)
    g.rgba = [0.55, 0.56, 0.58, 1]  # collides: the arm / a vessel can hit it
    for k, yl in enumerate((y0 + 0.07, y1 - 0.07)):
        _box(body, f"{body.name}_leg{k}", (-0.030 + 0.075, yl, 0.010), (0.12, 0.048, 0.020), rgba=blk)


FINRAY_MODE = os.environ.get("MJ_FINRAY", "vis")  # vis: Fin-Ray shown, stock jaws collide (default); 1: Fin-Ray collides; 0: stock only
FINRAY = FINRAY_MODE == "1"
FIN_DIR = os.environ.get("MJ_FINRAY_DIR", "D:/work/so101-carry-rl/assets/finray")


def _finray_jaws(robot, collide=True):
    """User 11/22 (no clipping through the vessels): the stock fixed finger and moving jaw are replaced by the Fin-Ray
    jaws + two blade layers each (rigid; meshes registered to the SO-101 link frames by ICP, cad/finray), visual AND
    collision, so the physics grasps with the same shape Isaac renders."""
    for bname, stock, parts in (("gripper", "wrist_roll_follower_so101_v1", ("jaw_fixed", "blade_fixed0", "blade_fixed1")),
                                ("moving_jaw_so101_v1", "moving_jaw_so101_v1", ("jaw_moving", "blade_moving0", "blade_moving1"))):
        body = robot.body(bname)
        for g in list(body.geoms):
            if g.meshname == stock and (collide or g.contype == 0):  # vis mode: the stock COLLISION geoms stay
                robot.delete(g)
        for part in parts:
            if robot.mesh(part) is None:
                me = robot.add_mesh()
                me.name = part
                me.file = os.path.join(FIN_DIR, part + ".stl")
            for vis in ((True, False) if collide else (True,)):
                g = body.add_geom()
                g.type = mujoco.mjtGeom.mjGEOM_MESH
                g.meshname = part
                g.rgba = [0.05, 0.05, 0.05, 1] if part.startswith("jaw") else [0.08, 0.08, 0.09, 1]
                if vis:
                    g.contype = g.conaffinity = 0
                    g.group = 2
                else:
                    g.group = 3
                    g.mass = 0.0
                    g.density = 0.0


PRB = FINRAY_MODE == "prb"
PRB_K = float(os.environ.get("MJ_PRB_K", 1.5))  # blade hinge stiffness (Nm/rad), carry-rl default
PRB_C = float(os.environ.get("MJ_PRB_C", 0.01))
PRB_ARM = float(os.environ.get("MJ_PRB_ARM", 1e-4))  # blade hinge armature (stability of the ~1 g segments)
PRB_SOLREF = float(os.environ.get("MJ_PRB_SOLREF", 0.005))  # pad contact time constant (TPU: soft)
PRB_SOLREF_STR = os.environ.get("MJ_PRB_SOLREF_STR", "-300000 -200")  # e.g. "-100000 -100": direct stiffness / damping
# (mass-independent: the default time-constant form makes a 10-30 g vessel wall soft enough for the pads to tunnel)
PAD_ENV = os.environ.get("MJ_PAD_ENV", "1") == "1"  # blades also collide with baskets / rack (no clipping)
PAD_BIT = 2  # blade pads / Fin-Ray jaws collide only with geoms whose conaffinity has this bit (vessels, baskets, rack, desk)


def _prb_robot_spec():
    """User 11/22 (soft gripper in MuJoCo): SO-101 with the Fin-Ray jaws and pseudo-rigid-body TPU blades from
    so101-carry-rl (src/carry/model.py): each blade's free part = 4 rigid segments on stiff hinges (bending in the
    closing plane) + the Fin-Ray back-edge coupling (a fixed tendon held at 0 by a soft equality: pushing the middle of
    the blade curls the tip inward and the blade wraps around the vessel). Collision = capsule rows along each
    segment's ridged front edge, plus the rigid Fin-Ray jaw hulls. Stock finger / moving jaw meshes are removed."""
    import re
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(FIN_DIR.rstrip("/\\")), "..", "src"))
    from carry import model as cm  # noqa: E402  (so101-carry-rl)
    blades = __import__("json").load(open(os.path.join(FIN_DIR, "finray_blades.json")))
    gen = os.path.join(os.path.dirname(FIN_DIR.rstrip("/\\")), "gen")
    pieces = [os.path.join(gen, f"blade_piece{k}.stl") for k in range(cm.N_SEG + 1)]
    if not all(os.path.exists(p) for p in pieces):
        pieces = cm._blade_segments_visual()
    src = open(SO101, encoding="utf-8").read()
    src = re.sub(r'\s*<geom[^>]*mesh="wrist_roll_follower_so101_v1"[^>]*/>', "", src)
    src = re.sub(r'\s*<geom[^>]*mesh="moving_jaw_so101_v1"[^>]*/>', "", src)
    jaw = ('<geom class="fr_vis" mesh="{0}" rgba="0.05 0.05 0.05 1"/>\n'
           '<geom class="fr_pad" type="mesh" mesh="{0}" group="3" mass="0"/>\n')
    fixed_xml = jaw.format("jaw_fixed") + cm.blade_chain_xml("fixed", blades["fixed"][0]["T_link_from_blade_mm"], PRB_K, PRB_C, PRB_ARM)
    moving_xml = jaw.format("jaw_moving") + cm.blade_chain_xml("moving", blades["moving"][0]["T_link_from_blade_mm"], PRB_K, PRB_C, PRB_ARM)
    # fixed and moving blades must touch each other (the real ridges meet at ~-17 deg and sandwich the wall); without
    # it a fully closed gripper drives the blades through each other and crushes the wall between them (solver blow-up).
    # bits: fixed pads contype 2 / conaffinity 4, moving pads contype 2|4 / conaffinity 0 -> fixed<->moving and both<->
    # vessels collide, never pads of the same blade
    fixed_xml = fixed_xml.replace('class="fr_pad"', 'class="fr_pad" conaffinity="4"')
    moving_xml = moving_xml.replace('class="fr_pad"', 'class="fr_pad" contype="6"')
    # user 11/22: the wrist camera mount (cad/finray/wrist_cam_mount_link.stl, gripper-link frame, option B) is part of
    # the gripper: visual + collision (convex hull, conservative), and the OV9732 wrist camera at its lens window
    # (finray_frames.json: optical centre, axis (0,-0.634,-0.773), image down along the plate; 90 deg diagonal -> fovy 62)
    mount = ('<geom class="fr_vis" mesh="wrist_cam_mount" rgba="0.05 0.05 0.05 1"/>\n'
             '<geom type="mesh" mesh="wrist_cam_mount" group="3" mass="0" contype="1" conaffinity="1"/>\n'
             '<camera name="wrist_cam" pos="-0.000914 0.072624 -0.029348" xyaxes="1 0 0 0 0.773 -0.634" fovy="62"/>\n')
    src = src.replace('<!-- Frame gripperframe -->', fixed_xml + mount + '\n<!-- Frame gripperframe -->')
    src = re.sub(r'(<joint axis="0 0 1" name="gripper"[^>]*/>)', lambda mo: mo.group(1) + "\n" + moving_xml, src)
    src = src.replace('<mesh file="moving_jaw_so101_v1.stl"/>', "").replace('<mesh file="wrist_roll_follower_so101_v1.stl"/>', "")
    assets = [f'<mesh name="jaw_fixed" file="{os.path.join(FIN_DIR, "jaw_fixed.stl")}"/>',
              f'<mesh name="jaw_moving" file="{os.path.join(FIN_DIR, "jaw_moving.stl")}"/>']
    assets += [f'<mesh name="blade_piece{k}" file="{p}"/>' for k, p in enumerate(pieces)]
    assets.append(f'<mesh name="wrist_cam_mount" file="{os.path.join(ROOT, "cad", "finray", "wrist_cam_mount_link.stl")}"/>')
    src = src.replace("<asset>", "<asset>\n" + "\n".join(a.replace("\\", "/") for a in assets), 1)
    src = src.replace('meshdir="assets"', f'meshdir="{os.path.join(os.path.dirname(SO101), "assets")}"'.replace("\\", "/"))
    dflt = (f'<default class="fr_vis"><geom type="mesh" contype="0" conaffinity="0" group="2" rgba="0.08 0.08 0.09 1" mass="0"/></default>'
            f'<default class="fr_pad"><geom contype="{PAD_BIT}" conaffinity="0" group="3" condim="6" friction="1.5 0.05 0.01" '
            f'solref="{PRB_SOLREF_STR}" solimp="0.95 0.99 0.001 0.5 2" rgba="0.1 0.4 0.9 0.4"/></default>'
            f'<default class="fr_hinge"><joint type="hinge" limited="true" range="-0.7 0.7"/></default>')
    src = src.replace("<default>", "<default>\n" + dflt, 1)
    src = src.replace("</mujoco>", cm.finray_coupling_xml() + "\n</mujoco>")
    # the Fin-Ray blades only meet at about -17 deg (finray.Q_TOUCH_DEG); the stock -10 deg stop came from the stock
    # jaws touching, which are gone: open the gripper joint / servo range to -20 deg so a 2.5 mm wall can be squeezed
    src = src.replace('range="-0.17453297762778586 1.7453291995659765"', 'range="-0.35 1.7453291995659765"')
    src = src.replace('ctrlrange="-0.17453 1.74533"', 'ctrlrange="-0.35 1.74533"')
    return mujoco.MjSpec.from_string(src)


def _prb_coupling(spec, s):
    """The robot spec's back-edge tendons / equalities, re-added on the scene (attach only moves the body tree)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(FIN_DIR.rstrip("/\\")), "..", "src"))
    from carry import model as cm  # noqa: E402
    ys = np.linspace(cm.Y_CLAMP, cm.Y_TIP, cm.N_SEG + 1)[:cm.N_SEG]
    w = [(cm.back_x(y) - cm.front_x(y)) / 1000.0 for y in ys]
    for jaw in ("fixed", "moving"):
        name = f"{s}_{jaw}_backedge"
        if spec.tendon(name) is not None:
            continue
        t = spec.add_tendon()
        t.name = name
        for i in range(cm.N_SEG):
            t.wrap_joint(f"{s}_{jaw}_hinge{i}", w[i])
        e = spec.add_equality()
        e.name = name + "_eq"
        e.type = mujoco.mjtEq.mjEQ_TENDON
        e.name1 = name
        e.data[:5] = 0.0
        e.solref = [0.02, 1.0]
        e.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]


def build(sleeve=True, rack=True):
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.memory = (256 if PRB else 128) * 1024 * 1024
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3
    spec.compiler.degree = False
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    floor = spec.worldbody.add_geom()
    floor.name = "desk"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [1.5, 1.5, 0.05]
    floor.rgba = [0.06, 0.06, 0.07, 1]
    floor.friction = [0.8, 0.01, 0.001]
    light = spec.worldbody.add_light()
    light.pos = [0.17, 0, 2.0]
    light.dir = [0, 0, -1]
    light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    for s, x, yaw in zip(SIDES, PAN_X, YAW):
        robot = _prb_robot_spec() if PRB else mujoco.MjSpec.from_file(SO101)  # attach moves the body tree out: one per arm
        if FINRAY_MODE in ("1", "vis"):
            _finray_jaws(robot, collide=FINRAY)
        st = spec.worldbody.add_body()
        st.name = f"{s}stage"
        st.pos = [x, PAN_Y[SIDES.index(s)], 0]
        st.quat = _quat_z(yaw)
        _stage_visual(st)
        car = st.add_body()
        car.name = f"{s}carriage"
        car.mass = 0.3
        car.inertia = [1e-3, 1e-3, 1e-3]
        car.explicitinertial = True
        jt = car.add_joint()
        jt.name = f"{s}slide"
        jt.type = mujoco.mjtJoint.mjJNT_SLIDE
        jt.axis = [0, 1, 0]
        jt.range = [-SLIDE_MAX, SLIDE_MAX]
        jt.damping = [20.0, 0.0, 0.0]
        _box(car, f"{s}carriage_plate", (-0.010, 0, 0.062 + 0.004 - 0.026), (0.124, 0.132, 0.018), rgba=(0.03, 0.03, 0.03, 1),
             collide=False)
        _box(car, f"{s}t8_nut", (0.025, 0.0, 0.072), (0.022, 0.018, 0.022), rgba=(0.62, 0.45, 0.17, 1), collide=False)  # brass nut
        fr = car.add_frame()
        fr.pos = [-PAN_IN_BASE, 0, BASE_Z]
        fr.attach_body(robot.body("base"), f"{s}_", "")
        if PRB:
            _prb_coupling(spec, s)
        act = spec.add_actuator()
        act.name = f"{s}slide"
        act.target = f"{s}slide"
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        kp, kv = 3000.0, 150.0
        act.gainprm[0] = kp
        act.biasprm[0], act.biasprm[1], act.biasprm[2] = 0.0, -kp, -kv
        act.ctrlrange = [-SLIDE_MAX, SLIDE_MAX]
        act.forcerange = [-60, 60]
    for j in range(3):
        _basket(spec, f"basket{j}", BASKET_RGBA[j])
    for i in range(6):
        _vessel(spec, f"obj{i}", GEO[OBJ_TYPE[i]], OBJ_RGBA[i])
    if rack:
        _rack(spec, sleeve)
    cam = spec.worldbody.add_camera()
    cam.name = "top"
    cam.pos = [0.17, -0.95, 0.85]
    xa, ya = np.array([1.0, 0, 0]), np.array([0, 0.67, 0.74]) / np.linalg.norm([0, 0.67, 0.74])
    rm = np.stack((xa, ya, np.cross(xa, ya)), 1)  # camera looks along its -z
    qc = np.zeros(4)
    mujoco.mju_mat2Quat(qc, rm.flatten())
    cam.quat = list(qc)
    # PRB: keep MuJoCo's default (semi-implicit Euler, implicit joint damping). implicitfast made the vessel crushed
    # between a blade and a basket wall blow up (half the episodes; Euler: none, 90.5% vs 18.8% on seed 81)
    if os.environ.get("MJ_INTEGRATOR") == "implicitfast":
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = float(os.environ.get("MJ_TIMESTEP", spec.option.timestep))
    spec.option.impratio = float(os.environ.get("MJ_IMPRATIO", spec.option.impratio))
    m = spec.compile()
    # jaw friction + softer, stickier contact on the pads (stock jaws collide with their convex hulls)
    for g in range(m.ngeom):
        bn = m.body(m.geom_bodyid[g]).name
        if "_seg" in bn and m.geom_contype[g]:  # PRB pads: keep their class
            continue
        if bn.startswith("obj") or (PAD_ENV and (bn == "rack" or bn.startswith("basket"))):  # blades touch the vessels only: a ~1 g blade segment pinned between a vessel and a
            # static basket wall / the rack blows the solver up (the planner keeps the blades off those anyway)
            m.geom_conaffinity[g] |= PAD_BIT
        if bn.endswith("gripper") or bn.endswith("moving_jaw_so101_v1"):
            m.geom_friction[g] = [1.5, float(os.environ.get("MJ_TORS", 0.05)), float(os.environ.get("MJ_ROLL", 0.01))]
            m.geom_condim[g] = 6  # torsional + rolling friction: a rim-pinched bowl must not pivot about the pinch
        elif bn.startswith("obj"):
            m.geom_condim[g] = 6
            m.geom_friction[g] = [1.2, float(os.environ.get("MJ_TORS", 0.05)), float(os.environ.get("MJ_ROLL", 0.01))]
        elif bn == "rack" or bn.startswith("basket"):  # PETG on PP: low friction (priority: these values win)
            m.geom_priority[g] = 1
            m.geom_friction[g] = [0.3, 0.005, 0.0005]
    for b in range(m.nbody):  # the broadphase filters on the per-body OR of the geom bits (set at compile): refresh
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        if gs:
            m.body_contype[b] = int(np.bitwise_or.reduce(m.geom_contype[gs]))
            m.body_conaffinity[b] = int(np.bitwise_or.reduce(m.geom_conaffinity[gs]))
    return spec, m


class Ids:
    """Index helpers into a compiled model."""

    def __init__(self, m):
        self.m = m
        self.qadr = {s: [m.joint(f"{s}_{j}").qposadr[0] for j in ARM_J] for s in SIDES}
        self.dadr = {s: [m.joint(f"{s}_{j}").dofadr[0] for j in ARM_J] for s in SIDES}
        self.grip_q = {s: m.joint(f"{s}_{GRIP_J}").qposadr[0] for s in SIDES}
        self.slide_q = {s: m.joint(f"{s}slide").qposadr[0] for s in SIDES}
        self.slide_d = {s: m.joint(f"{s}slide").dofadr[0] for s in SIDES}
        self.act = {s: [m.actuator(f"{s}_{j}").id for j in ARM_J] for s in SIDES}
        self.act_grip = {s: m.actuator(f"{s}_{GRIP_J}").id for s in SIDES}
        self.act_slide = {s: m.actuator(f"{s}slide").id for s in SIDES}
        self.gripper = {s: m.body(f"{s}_gripper").id for s in SIDES}
        self.jaw = {s: m.body(f"{s}_moving_jaw_so101_v1").id for s in SIDES}
        self.site = {s: m.site(f"{s}_gripperframe").id for s in SIDES}
        self.shoulder = {s: m.body(f"{s}_shoulder").id for s in SIDES}
        self.obj = [m.body(f"obj{i}").id for i in range(6)]
        self.obj_q = [m.joint(f"obj{i}_free").qposadr[0] for i in range(6)]
        self.obj_d = [m.joint(f"obj{i}_free").dofadr[0] for i in range(6)]
        self.basket = [m.body(f"basket{j}").id for j in range(3)]
        self.jrange = {s: np.array([m.jnt_range[m.joint(f"{s}_{j}").id] for j in ARM_J]) for s in SIDES}


def render(m, d, path, cam="top", w=960, h=720):
    r = mujoco.Renderer(m, h, w)
    r.update_scene(d, camera=cam)
    img = r.render()
    import imageio.v2 as iio  # noqa: PLC0415

    os.makedirs(os.path.dirname(path), exist_ok=True)
    iio.imwrite(path, img)
    return path


if __name__ == "__main__":
    spec, m = build()
    d = mujoco.MjData(m)
    ids = Ids(m)
    for i in range(6):  # park the vessels in a row for the picture
        a = ids.obj_q[i]
        d.qpos[a:a + 3] = [0.05 + 0.06 * i, 0.27 if i < 3 else -0.27, 0.0]
        d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    for j, y in enumerate((-0.124, 0.0, 0.124)):
        m.body_pos[ids.basket[j]] = [0.16, y - 0.07, 0]
    mujoco.mj_forward(m, d)
    print(m.nq, m.nu, m.ngeom, "bodies", m.nbody)
    print(render(m, d, os.path.join(ROOT, "runs", "mj", "scene.png")))
