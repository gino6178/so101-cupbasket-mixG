"""hingetest.py: does LOWERING a rim-pinched cup (pinch = springy hinge, cup hangs slightly tilted) onto another cup nest
it when the aim is off? The holder is a position-controlled point (soft, force-limited like a small arm); the lower cup
is free on the floor (it may be pushed). Sweeps the aim offset. Geometry / contact as sim/mj/scene.py."""
import math, os, sys
import mujoco
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.mj import scene as S

g = S.CUP
M_CUP = float(os.environ.get("HT_MASS", 0.025))          # real cup ~25 g
K_HINGE = float(os.environ.get("HT_KH", 0.03))            # N m / rad at the pinch
KP = float(os.environ.get("HT_KP", 300.0)); FMAX = float(os.environ.get("HT_FMAX", 2.5))
EXTRA = float(os.environ.get("HT_EXTRA", 0.0))            # m: lower this much past the nominal nested height (push)
WIGGLE = float(os.environ.get("HT_WIGGLE", 0.0))
FIX = os.environ.get("HT_FIX", "0") == "1"                # the lower cup is held in place (by the other arm)          # m: radius of a slow circular search while pressing


def cup_geoms(b, name, rgba, ox=0.0, oz=0.0):
    a, t, h, nseg = g["alpha"], g["t"], g["h"], g["nseg"]
    length = h / math.cos(a); rc = 0.5 * (g["r_top"] + g["r_bot"]) - 0.5 * t / math.cos(a); width = 2 * g["r_top"] * math.tan(math.pi / nseg) + 0.0005
    for i in range(nseg):
        th = 2 * math.pi * i / nseg
        S._box(b, f"{name}_w{i}", (ox + rc * math.cos(th), rc * math.sin(th), oz + g["z0"] + h / 2), (t, width, length), S._quat_zy(th, a), rgba)
    side = math.sqrt(2) * (g["r_bot"] - 0.001)
    for i, rz in enumerate((0.0, math.pi / 4)):
        S._box(b, f"{name}_f{i}", (ox, 0, oz + g["floor"] / 2), (side, side, g["floor"]), S._quat_z(rz), rgba)
    b.mass = M_CUP; b.ipos = [ox, 0, oz + h * 0.4]; r2 = g["r_top"] ** 2
    b.inertia = [M_CUP * (r2 / 2 + h * h / 12)] * 2 + [M_CUP * r2]; b.explicitinertial = True


def build():
    spec = mujoco.MjSpec(); spec.option.timestep = 0.002; spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3; spec.compiler.degree = False
    fl = spec.worldbody.add_geom(); fl.name = "desk"; fl.type = mujoco.mjtGeom.mjGEOM_PLANE; fl.size = [1, 1, 0.05]; fl.friction = [0.8, 0.01, 0.001]
    lo = spec.worldbody.add_body(); lo.name = "lo"; lo.pos = [0, 0, 0.0005]
    if not FIX:
        j = lo.add_freejoint(); j.name = "lo_free"
    cup_geoms(lo, "lo", [1, 0, 0, 1])
    hd = spec.worldbody.add_body(); hd.name = "holder"; hd.pos = [0, 0, 0]; hd.mass = 0.05; hd.inertia = [1e-5] * 3; hd.explicitinertial = True
    for k, ax in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
        jj = hd.add_joint(); jj.name = "h" + "xyz"[k]; jj.type = mujoco.mjtJoint.mjJNT_SLIDE; jj.axis = ax; jj.damping = [3.0, 0, 0]
        ac = spec.add_actuator(); ac.name = "a" + "xyz"[k]; ac.target = jj.name; ac.trntype = mujoco.mjtTrn.mjTRN_JOINT
        ac.gaintype = mujoco.mjtGain.mjGAIN_FIXED; ac.biastype = mujoco.mjtBias.mjBIAS_AFFINE; ac.gainprm[0] = KP; ac.biasprm[1] = -KP
        ac.forcelimited = True; ac.forcerange = [-FMAX, FMAX]
    up = hd.add_body(); up.name = "up"; up.pos = [0, 0, 0]          # body origin = the pinch point on the rim (+x side)
    hj = up.add_joint(); hj.name = "pinch"; hj.type = mujoco.mjtJoint.mjJNT_HINGE; hj.axis = [0, 1, 0]; hj.stiffness = [K_HINGE, 0, 0]; hj.damping = [0.002, 0, 0]
    cup_geoms(up, "up", [0, 0, 1, 1], ox=-g["r_top"], oz=-g["rim"])
    return spec.compile()


m = build(); d = mujoco.MjData(m)
jx, jy, jz = (m.joint(n).qposadr[0] for n in ("hx", "hy", "hz")); qa = None if FIX else m.joint("lo_free").qposadr[0]; up_id = m.body("up").id; lo_id = m.body("lo").id


def run(ex, ey, t_low=1.5):
    mujoco.mj_resetData(m, d)
    z_hi = g["rim"] + g["rim"] + 0.02                       # pinch height with the upper cup's bottom 20 mm over the lower rim
    z_end = g["pitch"] + g["rim"] + 0.0005 - EXTRA          # pinch height of a nested upright cup
    x0 = g["r_top"] + ex                                    # pinch x so that the upper cup's axis is at ex
    d.qpos[jx], d.qpos[jy], d.qpos[jz] = x0, ey, z_hi; d.ctrl[:] = [x0, ey, z_hi]; mujoco.mj_forward(m, d)
    for _ in range(int(0.6 / m.opt.timestep)): mujoco.mj_step(m, d)        # let the cup hang
    hang = float(d.qpos[m.joint("pinch").qposadr[0]])
    pb = d.xpos[up_id] + d.xmat[up_id].reshape(3, 3) @ np.array([-g["r_top"], 0, -g["rim"]])
    x0 += ex - pb[0]; ey_c = ey + (ey - pb[1])
    for _ in range(int(0.5 / m.opt.timestep)):
        d.ctrl[:] = [x0, ey_c, z_hi]; mujoco.mj_step(m, d)
    ey = ey_c
    n = int(t_low / m.opt.timestep)
    for k in range(n + int(1.0 / m.opt.timestep)):
        s = min(1.0, k / n); wx = wy = 0.0
        if WIGGLE > 0 and s >= 0.6:
            ph = 2 * math.pi * 1.5 * (k * m.opt.timestep); r = WIGGLE * min(1.0, (s - 0.6) / 0.4 + (k - n) * m.opt.timestep if k > n else (s - 0.6) / 0.4)
            wx, wy = r * math.cos(ph), r * math.sin(ph)
        d.ctrl[:] = [x0 + wx, ey + wy, z_hi + (z_end - z_hi) * s]; mujoco.mj_step(m, d)
    pu = d.xpos[up_id] + d.xmat[up_id].reshape(3, 3) @ np.array([-g["r_top"], 0, -g["rim"]])     # upper cup's bottom centre
    pl = d.xpos[lo_id].copy(); Ru = d.xmat[up_id].reshape(3, 3); Rl = d.xmat[lo_id].reshape(3, 3)
    tu, tl = math.acos(max(-1, min(1, Ru[2, 2]))), math.acos(max(-1, min(1, Rl[2, 2])))
    nested = bool(np.linalg.norm(pu[:2] - pl[:2]) < 0.004 and abs((pu[2] - pl[2]) - g["pitch"]) < 0.006 and tu < 0.15 and tl < 0.15)
    return nested, tl < 0.15, float(np.linalg.norm(pl[:2])), hang


OFFS = [0.0, 0.004, 0.008, 0.012, 0.016, 0.020]
print(f"cup tolerance r_in - r_bot = {(g['r_in'] - g['r_bot'])*1e3:.1f} mm; cup {M_CUP*1e3:.0f} g, hinge {K_HINGE} N m/rad, holder kp {KP} N/m (limit {FMAX} N), extra push {EXTRA*1e3:.0f} mm, wiggle {WIGGLE*1e3:.0f} mm")
print("offset mm:          " + " ".join(f"{o*1e3:5.0f}" for o in OFFS) + "   (8 directions each)")
res, moved, up_ok = [], [], []
for off in OFFS:
    ok = 0; mv = []; lu = 0
    for k in range(8):
        ph = k * math.pi / 4; r, lo_up, dl, hang = run(off * math.cos(ph), off * math.sin(ph)); ok += r; mv.append(dl); lu += lo_up
    res.append(ok / 8); moved.append(np.mean(mv) * 1e3); up_ok.append(lu / 8)
print("nested:             " + " ".join(f"{v:5.2f}" for v in res))
print("lower cup moved mm: " + " ".join(f"{v:5.1f}" for v in moved))
print("lower cup upright:  " + " ".join(f"{v:5.2f}" for v in up_ok) + f"   | cup hangs at {math.degrees(hang):.1f} deg")
