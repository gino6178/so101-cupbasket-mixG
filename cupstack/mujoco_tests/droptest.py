"""droptest.py: how far off may a cup be released over another cup and still nest? No arm: the upper cup is let go from
a pose (xy offset, tilt, height) over an upright lower cup and the physics decides. Geometry / contact = sim/mj/scene.py."""
import itertools, math, os, sys
import mujoco
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim.mj import scene as S

g = S.CUP


def build():
    spec = mujoco.MjSpec(); spec.option.timestep = 0.002; spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3; spec.compiler.degree = False
    fl = spec.worldbody.add_geom(); fl.name = "desk"; fl.type = mujoco.mjtGeom.mjGEOM_PLANE; fl.size = [1, 1, 0.05]; fl.friction = [0.8, 0.01, 0.001]
    S._vessel(spec, "lo", g, [1, 0, 0, 1]); S._vessel(spec, "up", g, [0, 0, 1, 1])
    return spec.compile()


m = build(); d = mujoco.MjData(m)
qa = {n: m.joint(n + "_free").qposadr[0] for n in ("lo", "up")}; va = {n: m.joint(n + "_free").dofadr[0] for n in ("lo", "up")}


def quat_axis_angle(ax, ang):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(ax, float), ang); return q


def trial(off, phi, tilt, tdir, dz, settle=1.5):
    """Upper cup: tilted by `tilt` so that it leans towards direction tdir (its low bottom edge points to tdir); the
    reference point (low edge of the bottom when tilted, bottom centre when upright) is placed at the lower cup's axis
    + off * (cos phi, sin phi), at height rim + dz. Returns (nested, lower cup still upright)."""
    mujoco.mj_resetData(m, d)
    d.qpos[qa["lo"]:qa["lo"] + 7] = [0, 0, 0.0005, 1, 0, 0, 0]
    ax = np.array([-math.sin(tdir), math.cos(tdir), 0.0])        # rotate about the horizontal axis perpendicular to tdir
    q = quat_axis_angle(ax, tilt); R = np.zeros(9); mujoco.mju_quat2Mat(R, q); R = R.reshape(3, 3)
    ref_local = np.array([g["r_bot"] * math.cos(tdir), g["r_bot"] * math.sin(tdir), 0.0]) if tilt > 1e-6 else np.zeros(3)
    target = np.array([off * math.cos(phi), off * math.sin(phi), g["rim"] + dz])
    pos = target - R @ ref_local
    d.qpos[qa["up"]:qa["up"] + 7] = np.r_[pos, q]
    mujoco.mj_forward(m, d)
    for _ in range(int(settle / m.opt.timestep)):
        mujoco.mj_step(m, d)
    pu, pl = d.qpos[qa["up"]:qa["up"] + 3], d.qpos[qa["lo"]:qa["lo"] + 3]
    def tilt_of(qq):
        Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, qq); return math.acos(max(-1.0, min(1.0, Rm[8])))
    tu, tl = tilt_of(d.qpos[qa["up"] + 3:qa["up"] + 7]), tilt_of(d.qpos[qa["lo"] + 3:qa["lo"] + 7])
    nested = bool(np.linalg.norm(pu[:2] - pl[:2]) < 0.004 and abs((pu[2] - pl[2]) - g["pitch"]) < 0.006 and tu < 0.15 and tl < 0.15)
    return nested, bool(tl < 0.15)


OFFS = [0.0, 0.003, 0.006, 0.009, 0.012, 0.015, 0.018, 0.022]
PHIS = [k * math.pi / 4 for k in range(8)]
print(f"cup r_top {g['r_top']*1e3:.1f} r_bot {g['r_bot']*1e3:.1f} h {g['h']*1e3:.1f} r_in {g['r_in']*1e3:.1f} mm, tolerance r_in - r_bot = {(g['r_in'] - g['r_bot'])*1e3:.1f} mm, mass {g['mass']*1e3:.0f} g")
print("success over 8 offset directions; columns = offset of the reference point (mm): " + " ".join(f"{o*1e3:4.0f}" for o in OFFS))
CASES = [("upright, bottom 8 mm above the rim", 0.0, 0.008), ("upright, bottom 30 mm above the rim", 0.0, 0.030), ("upright, bottom 3 mm below the rim (pushed in)", 0.0, -0.003)]
for tl_ in (10, 20, 30):
    for dz in (0.004, -0.006, -0.015):
        CASES.append((f"tilt {tl_} deg, low edge {dz*1e3:+.0f} mm vs rim", math.radians(tl_), dz))
for name, tilt, dz in CASES:
    row = []; lo_ok = 0; n = 0
    for off in OFFS:
        ok = 0
        for phi in PHIS:
            for tdir in ((0.0,) if tilt == 0 else (0.0, math.pi / 2, math.pi)):   # lean direction vs the offset axis
                r, lu = trial(off, phi, tilt, tdir + 0.0, dz); ok += r; lo_ok += lu; n += 1
        row.append(ok / (len(PHIS) * (1 if tilt == 0 else 3)))
    print(f"{name:46s} " + " ".join(f"{v:4.2f}" for v in row) + f"   lower cup kept upright {lo_ok / n:.2f}")
