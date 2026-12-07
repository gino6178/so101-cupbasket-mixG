"""Fin-Ray gripper (user 11/21: MakerWorld 2075813, black TPU blades) + the user's wrist camera mount on the SO-101.

Switch: ``WX_GRIPPER=finray`` (default ``stock``; read by wx_env / wx_real / det_record). Built from
``cad/finray`` (read_3mf.py -> register.py -> make_finray.py -> make_usd.py):

  * visuals: the stock fixed jaw (``gripper/visuals/wrist_roll_follower_so101_v1``), moving jaw and the stock wowrobo
    camera housing are hidden; ``gripper/FinRay`` references cad/finray/usd/finray_fixed.usda (Fin-Ray fixed jaw,
    its two blades, camera mount base + top) and ``moving_jaw_so101_v1/FinRay`` finray_moving.usda (moving jaw + two
    blades), all with the material ``.../FinRay/Looks/FinRayBlack`` (dark matte; det_record recolours it per env).
  * collisions (``WX_FINRAY_COLLIDE=1``, default): the stock jaw / camera-mount colliders are switched off and one
    convex hull per Fin-Ray part is used (jaws, each blade, mount base / top). The real blades are compliant TPU
    (Fin-Ray effect); here they are rigid hulls (the ribs' openings are filled).
  * wrist camera: the asset's ``gripper/wowrobo_2MP_camera`` prim is moved to the lens window of the new mount
    (lens centre, optical axis along the window normal, image up along the plate = blades at the image bottom);
    wx_real's diagonal FOV default becomes 90 +- 3 deg (user: OV9732 90 deg).

Link mass / inertia are authored on the links, so the extra colliders do not change the dynamics.
"""

from __future__ import annotations

import math
import os

GRIPPER = os.environ.get("WX_GRIPPER", "stock").lower()
ON = GRIPPER == "finray"
COLLIDE = os.environ.get("WX_FINRAY_COLLIDE", "1") == "1"
MOUNT = os.environ.get("WX_FINRAY_MOUNT", "new").lower()
"""Wrist camera mount (user 11/21: collect with both): ``new`` = the user's mount on the Fin-Ray fixed jaw (camera moved
to its lens window, 90 deg diagonal FOV); ``old`` = the stock wowrobo housing and camera pose (100 deg) with the Fin-Ray
blades - the new mount's parts are hidden / not colliding."""
NEW_MOUNT_PARTS = ("cam_mount_base", "cam_mount_top", "cam_board", "cam_lens")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USD_DIR = os.environ.get("WX_FINRAY_DIR", os.path.join(_REPO, "cad", "finray", "usd"))
if not os.path.isdir(USD_DIR):  # wx_run copies this file into IsaacLabTutorial: fall back to the handoff repo
    USD_DIR = r"D:\work\so101-cupbasket-handoff\cad\finray\usd"

# Wrist camera on the new mount, gripper link frame (cad/finray/finray_frames.json, mount option B): the OV9732 board
# is screwed onto the BACK face of the mount's top plate, the lens looks out of the 30 mm opening along the plate normal;
# optical centre 4 mm behind the plate's front face. Optical axis (ROS z) and image down (ROS y). Stock wowrobo: (-1.9, 52.3, -58.5) mm, axis
# (0, -0.57, -0.82).
CAM_POS = (-0.000914, 0.072624, -0.029348)
CAM_Z = (0.0, -0.634, -0.773)       # forward
CAM_Y = (0.0, -0.773, 0.634)        # image down
CAM_X = (1.0, 0.0, 0.0)             # image right
WRIST_DFOV, WRIST_DFOV_J = 90.0, 3.0

# Blade tips (outermost vertices) for TCP / grasp planning, metres: fixed in the gripper link, moving in its link.
FIXED_TIP = (-0.0173, -0.0031, -0.1084)      # stock FIXED_FINGERTIP_OFFSET (-0.01289, -0.00022, -0.0986)
MOVING_TIP = (-0.0079, -0.0899, 0.0154)      # stock MOVING_FINGERTIP_OFFSET (-0.0068, -0.0766, 0.0189)
Q_TOUCH_DEG = -17.0  # jaw angle where the moving blades first touch the fixed blades (ridges mesh)

STOCK_VISUALS = ("gripper/visuals/wrist_roll_follower_so101_v1", "moving_jaw_so101_v1/visuals/moving_jaw_so101_v1",
                 "gripper/visuals/camera_mount")
STOCK_COLLIDERS = ("gripper/collisions/wrist_roll_follower_so101_v1", "gripper/collisions/camera_mount",
                   "moving_jaw_so101_v1/collisions")


def _usd_cam_quat():
    """USD camera orientation (looks along -z, +y up) as Gf.Quatd for the gripper-link-local transform."""
    from pxr import Gf

    z_usd = tuple(-c for c in CAM_Z)
    y_usd = tuple(-c for c in CAM_Y)
    m = Gf.Matrix3d(*CAM_X, *y_usd, *z_usd)  # rows = basis vectors (USD row-vector convention)
    return m.ExtractRotation().GetQuat() if hasattr(m, "ExtractRotation") else Gf.Rotation(m).GetQuat()


def apply(stage, robot_path: str, collide: bool = COLLIDE) -> None:
    """Swap the stock jaws for the Fin-Ray parts on one spawned SO-101 (prim ``robot_path``)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    for rel in STOCK_VISUALS:
        if MOUNT == "old" and rel.endswith("camera_mount"):
            continue  # keep the stock camera housing
        p = stage.GetPrimAtPath(f"{robot_path}/{rel}")
        if p.IsValid():
            UsdGeom.Imageable(p).MakeInvisible()
    for link, usd in (("gripper", "finray_fixed.usda"), ("moving_jaw_so101_v1", "finray_moving.usda")):
        path = os.path.join(USD_DIR, usd)
        if not os.path.exists(path):
            raise FileNotFoundError(f"WX_GRIPPER=finray needs {path} (cad/finray/make_usd.py)")
        prim = stage.DefinePrim(f"{robot_path}/{link}/FinRay", "Xform")
        prim.GetReferences().AddReference(path.replace("\\", "/"))
        if not collide:
            col = stage.GetPrimAtPath(f"{robot_path}/{link}/FinRay/collisions")
            if col.IsValid():
                col.SetActive(False)
        if MOUNT == "old" and link == "gripper":
            for kind in ("visuals", "collisions"):
                for part in NEW_MOUNT_PARTS:
                    q = stage.GetPrimAtPath(f"{robot_path}/{link}/FinRay/{kind}/{part}")
                    if q.IsValid():
                        q.SetActive(False)
    if collide:
        for rel in STOCK_COLLIDERS:
            if MOUNT == "old" and rel.endswith("camera_mount"):
                continue  # the stock housing stays (and keeps colliding)
            root = stage.GetPrimAtPath(f"{robot_path}/{rel}")
            if not root.IsValid():
                continue
            for p in Usd.PrimRange(root):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    p.RemoveAPI(UsdPhysics.CollisionAPI)
                    p.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                    p.RemoveProperty("physics:collisionEnabled")
                    p.RemoveProperty("physics:approximation")
    cam = stage.GetPrimAtPath(f"{robot_path}/gripper/wowrobo_2MP_camera")
    if cam.IsValid() and MOUNT != "old":
        x = UsdGeom.Xformable(cam)
        x.ClearXformOpOrder()
        for name in list(cam.GetPropertyNames()):
            if name.startswith("xformOp:"):
                cam.RemoveProperty(name)
        x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*CAM_POS))
        x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_usd_cam_quat())


# ---------------------------------------------------------------------------------------------------- soft blades
# WX_FINRAY_PRB=1 (user 11/22: "軟性夾爪在 isaac 要去動"): the rigid Fin-Ray blade meshes are replaced by the same
# pseudo-rigid-body blades as the MuJoCo model (sim/mj/scene.py MJ_FINRAY=prb, from so101-carry-rl src/carry/model.py):
# the free part of each blade = 4 rigid segments on revolute joints about the blade thickness axis (bending in the
# closing plane) with a spring (stiffness PRB_K Nm/rad, damping PRB_C) - Isaac Lab drives them with an implicit actuator
# at target 0 (see prb_actuator_cfg). Contact = capsule rows along each segment's ridged front edge (both blade layers).
# Not modelled here (yet): the MuJoCo back-edge coupling tendon (Fin-Ray wrap); each segment is an independent spring.
PRB = os.environ.get("WX_FINRAY_PRB", "0") == "1"
PRB_K = float(os.environ.get("WX_FINRAY_PRB_K", 1.5))
PRB_C = float(os.environ.get("WX_FINRAY_PRB_C", 0.03))
PRB_ARM = float(os.environ.get("WX_FINRAY_PRB_ARM", 1e-4))
PRB_DIR = os.environ.get("WX_FINRAY_PRB_DIR", os.path.join(_REPO, "cad", "finray", "prb"))
if not os.path.isdir(PRB_DIR):
    PRB_DIR = r"D:\work\so101-cupbasket-handoff\cad\finray\prb"
_N_SEG, _Y_CLAMP, _Y_TIP, _LAYER_DZ, _CAP_R = 4, 26.4, -33.6, 17.0, 2.0
_CAP_ROWS = (-3.0, 0.0, 3.0)
_SEG_MASS = 0.003  # kg per segment (two layers, TPU)
_JAW_LINK = {"fixed": "gripper", "moving": "moving_jaw_so101_v1"}


def _front_x(y):
    return -18.1 - 0.130 * y  # blade-own front (contact) edge x (mm) at blade y (fit to the 3MF outline)


def _stl_points(path):
    """Binary STL -> (points Nx3 float, face index counts, indices) for a UsdGeom.Mesh (metres, as stored)."""
    import numpy as np

    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), "<u4")[0])
        data = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    pts = data["v"].reshape(-1, 3).astype(float)
    return pts, [3] * n, list(range(3 * n))


def _quat_of(R):
    import numpy as np

    from pxr import Gf

    m = Gf.Matrix3d(*np.asarray(R, dtype=float).T.flatten().tolist())  # USD row-vector convention: rows = basis
    q = m.ExtractRotation().GetQuat()
    return Gf.Quatf(q.GetReal(), *q.GetImaginary())


def prb_joint_names():
    return [f"{jaw}_hinge{i}" for jaw in ("fixed", "moving") for i in range(_N_SEG)]


def add_prb(stage, robot_path: str) -> None:
    """Segmented spring blades on one spawned SO-101 (after ``apply``): bodies ``<robot>/<jaw>_seg<i>`` (flat under the
    robot like its links), revolute joints ``<robot>/joints/<jaw>_hinge<i>`` (parent = jaw link / previous segment)."""
    import json

    import numpy as np
    from pxr import Gf, UsdGeom, UsdPhysics

    blades = json.load(open(os.path.join(PRB_DIR, "finray_blades.json")))
    xc = UsdGeom.XformCache()
    root = stage.GetPrimAtPath(robot_path)
    meshes = {}
    for k in range(_N_SEG + 1):
        meshes[k] = _stl_points(os.path.join(PRB_DIR, f"blade_piece{k}.stl"))
    for jaw, link in _JAW_LINK.items():
        for kind in ("visuals", "collisions"):  # the rigid blades of the Fin-Ray USD go away
            for b in ("blade0", "blade1"):
                p = stage.GetPrimAtPath(f"{robot_path}/{link}/FinRay/{kind}/{b}")
                if p.IsValid():
                    p.SetActive(False)
        T = np.array(blades[jaw][0]["T_link_from_blade_mm"], dtype=float)
        R, t = T[:3, :3], T[:3, 3]
        link_prim = stage.GetPrimAtPath(f"{robot_path}/{link}")
        M_link = np.array(xc.ComputeRelativeTransform(link_prim, root)[0]).T  # 4x4 column-vector, link -> robot
        # clamped base piece (rigid on the jaw), both layers
        for li, lz in enumerate((0.0, _LAYER_DZ)):
            mesh = UsdGeom.Mesh.Define(stage, f"{robot_path}/{link}/FinRayPRB/base{li}")
            pts, cnt, idx = meshes[0]
            off = (R @ np.array([0, 0, lz]) + t) / 1000.0
            w = (R @ pts.T).T + off
            mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in w])
            mesh.CreateFaceVertexCountsAttr(cnt)
            mesh.CreateFaceVertexIndicesAttr(idx)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
        ys = np.linspace(_Y_CLAMP, _Y_TIP, _N_SEG + 1)
        prev, prev_h = link_prim, None
        for i in range(_N_SEG):
            h = np.array([_front_x(ys[i]), ys[i], 0.0])
            # segment frame: origin at the hinge, blade orientation (all aligned at rest)
            M_seg_link = np.eye(4)
            M_seg_link[:3, :3] = R
            M_seg_link[:3, 3] = (R @ h + t) / 1000.0
            M = M_link @ M_seg_link
            seg = UsdGeom.Xform.Define(stage, f"{robot_path}/{jaw}_seg{i}")
            seg.AddTransformOp().Set(Gf.Matrix4d(*M.T.flatten().tolist()))
            sp = seg.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(sp)
            ms = UsdPhysics.MassAPI.Apply(sp)
            ms.CreateMassAttr(_SEG_MASS)
            ms.CreateDiagonalInertiaAttr(Gf.Vec3f(2e-6, 2e-6, 2e-6))
            ms.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
            a2 = np.array([_front_x(ys[i]), ys[i]])
            b2 = np.array([_front_x(ys[i + 1]), ys[i + 1]])
            d = b2 - a2
            L = float(np.linalg.norm(d))
            ang = math.atan2(d[1], d[0])
            n = np.array([-math.sin(ang), math.cos(ang)])
            if n[0] < 0:
                n = -n
            mid = (a2 + b2) / 2 - h[:2] + n * _CAP_R
            for li, lz in enumerate((0.0, _LAYER_DZ)):
                for zi, dz in enumerate(_CAP_ROWS):
                    cap = UsdGeom.Capsule.Define(stage, f"{robot_path}/{jaw}_seg{i}/pad{li}{zi}")
                    cap.CreateAxisAttr("X")
                    cap.CreateRadiusAttr(_CAP_R / 1000.0)
                    cap.CreateHeightAttr(L / 1000.0)
                    cap.AddTranslateOp().Set(Gf.Vec3d(mid[0] / 1000.0, mid[1] / 1000.0, (lz + dz) / 1000.0))
                    cap.AddOrientOp().Set(Gf.Quatf(math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)))
                    UsdGeom.Imageable(cap).MakeInvisible()
                    UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
                vm = UsdGeom.Mesh.Define(stage, f"{robot_path}/{jaw}_seg{i}/visual{li}")
                pts, cnt, idx = meshes[i + 1]
                w = pts - h / 1000.0 + np.array([0, 0, lz / 1000.0])
                vm.CreatePointsAttr([Gf.Vec3f(*p) for p in w])
                vm.CreateFaceVertexCountsAttr(cnt)
                vm.CreateFaceVertexIndicesAttr(idx)
                vm.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
            j = UsdPhysics.RevoluteJoint.Define(stage, f"{robot_path}/joints/{jaw}_hinge{i}")
            j.CreateAxisAttr("Z")
            j.CreateBody0Rel().SetTargets([prev.GetPath()])
            j.CreateBody1Rel().SetTargets([sp.GetPath()])
            if i == 0:
                j.CreateLocalPos0Attr(Gf.Vec3f(*((R @ h + t) / 1000.0)))
                j.CreateLocalRot0Attr(_quat_of(R))
            else:
                j.CreateLocalPos0Attr(Gf.Vec3f(*((h - prev_h) / 1000.0)))
                j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            j.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLowerLimitAttr(-40.0)
            j.CreateUpperLimitAttr(40.0)
            dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
            dr.CreateTypeAttr("force")
            dr.CreateStiffnessAttr(PRB_K * math.pi / 180.0)  # USD angular drive gains are per degree
            dr.CreateDampingAttr(PRB_C * math.pi / 180.0)
            dr.CreateTargetPositionAttr(0.0)
            prev, prev_h = sp, h


PRB_SOLREF = tuple(float(v) for v in os.environ.get("WX_FINRAY_PRB_SOLREF", "-70000,-500").split(","))
PRB_GRIP_LO_DEG = float(os.environ.get("WX_FINRAY_PRB_GRIP_LO", -20.05))  # gripper stop (deg): blades meet ~-16/-17
_PRB_CB = {"done": False}
PRB_VESSEL_MU = os.environ.get("WX_FINRAY_VESSEL_MU", "0") == "1"
PRB_RACK_MU = float(os.environ.get("WX_FINRAY_RACK_MU", 0.3))
PRB_BB = os.environ.get("WX_FINRAY_PRB_BB", "1") == "1"  # fixed <-> moving blade pad contact
PRB_STIFF = os.environ.get("WX_FINRAY_PRB_STIFF", "0") == "1"  # direct-stiffness pad contact: flung the vessels in V4 (4/4 dropped), off


def _prb_contacts(_event) -> None:
    """Newton MODEL_INIT (after the workshop contact setup), agent audit 11/23:
    * fixed <-> moving blade pads must collide (the articulation's self-collision filter drops every pair; the real
      ridges meet at ~-17 deg and sandwich the wall - without it a closed gripper drives the pads through each other);
    * pad contact in MuJoCo's direct (stiffness, damping) form, mass-independent (the default ke/kd -> ~8e3 s^-2 after
      MJWarp's REFSAFE was ~37x softer than the MuJoCo model: a 2-3 N squeeze sank the pads 1-2 mm into a 2.5 mm wall);
    * pad friction / condim like the MuJoCo model (1.5, torsional 0.05, rolling 0.01, condim 6)."""
    import warp as wp
    from isaaclab.sim import SimulationContext
    from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

    sim = SimulationContext.instance()
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
    lab = builder.shape_label
    pad = {i for i, l in enumerate(lab) if "_seg" in l and "/pad" in l}

    def robot_of(i):
        return lab[i].split("_seg")[0].rsplit("/", 1)[0]

    def jaw_of(i):
        return "fixed" if "/fixed_seg" in lab[i] else "moving"

    pairs = builder.shape_collision_filter_pairs
    keep = pairs
    if PRB_BB:
        keep = [pr for pr in pairs if not (pr[0] in pad and pr[1] in pad and robot_of(pr[0]) == robot_of(pr[1])
                                           and jaw_of(pr[0]) != jaw_of(pr[1]))]
        builder.shape_collision_filter_pairs = keep
    attrs = builder.custom_attributes
    for key in ("mujoco:solref", "mujoco:solref_mode", "mujoco:condim"):
        a = attrs.get(key)
        if a is not None and a.values is None:
            a.values = {}
    for i in pad:
        builder.shape_material_mu[i] = 1.5
        builder.shape_material_mu_torsional[i] = 0.05
        builder.shape_material_mu_rolling[i] = 0.01
        if PRB_STIFF and attrs.get("mujoco:solref") is not None:
            attrs["mujoco:solref"].values[i] = wp.vec2(*PRB_SOLREF)
        if PRB_STIFF and attrs.get("mujoco:solref_mode") is not None:
            attrs["mujoco:solref_mode"].values[i] = 1  # SOLREF_MODE_RAW
        if attrs.get("mujoco:condim") is not None:
            attrs["mujoco:condim"].values[i] = 6
    # rack / baskets: PETG on PP, low friction as in the MuJoCo model (0.3) - with the workshop default the tilted cup
    # stuck on the funnel slope instead of sliding into the bore (Isaac rack 9/18, cups jammed at z ~0.12 m)
    low = [i for i, l in enumerate(lab) if "/rack" in l.lower() or "/basket" in l.lower()]
    for i in low:
        builder.shape_material_mu[i] = PRB_RACK_MU
    print(f"FINRAY_PRB rack/basket shapes={len(low)} mu={PRB_RACK_MU}", flush=True)
    # vessels as in the MuJoCo model (mu 1.2, torsional 0.05, rolling 0.01, condim 6): with the workshop mu 0.7 /
    # condim 3 a rim-pinched cup pivots about the pinch (hang 0.9 rad vs 0.1 in MuJoCo) and slides out (agent audit)
    # off by default: Newton mixes the pair's friction, so mu 1.2 cups stuck on the 0.3 funnel (rack 14/18 -> 11/18)
    ves = [i for i, l in enumerate(lab) if "/obj" in l.lower() and "_seg" not in l] if PRB_VESSEL_MU else []
    for i in ves:
        builder.shape_material_mu[i] = 1.2
        builder.shape_material_mu_torsional[i] = 0.05
        builder.shape_material_mu_rolling[i] = 0.01
        if attrs.get("mujoco:condim") is not None:
            attrs["mujoco:condim"].values[i] = 6
    print(f"FINRAY_PRB vessel shapes={len(ves)} mu=1.2 condim=6", flush=True)
    print(f"FINRAY_PRB contacts: pads={len(pad)} unfiltered fixed<->moving pairs={len(pairs) - len(keep)} "
          f"solref={PRB_SOLREF} solref_attr={'mujoco:solref' in attrs}", flush=True)


def _register_prb_contacts():
    if _PRB_CB["done"]:
        return
    from isaaclab.physics import PhysicsEvent, PhysicsManager

    PhysicsManager.register_callback(_prb_contacts, PhysicsEvent.MODEL_INIT, name="finray_prb_contacts")
    _PRB_CB["done"] = True


def prb_actuator_cfg():
    """Implicit spring actuator for the blade hinges (target 0 = straight blade)."""
    from isaaclab.actuators import ImplicitActuatorCfg

    # armature as in the carry-rl MuJoCo PRB model (1e-4): the ~3 g segments alone (inertia ~2e-7) on a 1.5 Nm/rad
    # spring ring at ~2700 rad/s - far past Isaac's step - and flung the vessels (V4 im_prb: 0/8, vessels 0.3 m off)
    return ImplicitActuatorCfg(joint_names_expr=[r"(fixed|moving)_hinge\d"], stiffness=PRB_K, damping=PRB_C,
                               armature=PRB_ARM, effort_limit_sim=5.0, velocity_limit_sim=20.0)


def spawn_wrapper(base_func):
    """A clone-decorated spawn function: the robot's own spawn (``base_func`` = tutorial ``_spawn_so101``) + ``apply``."""
    from isaaclab.sim.utils import clone

    inner = getattr(base_func, "__wrapped__", base_func)

    def _spawn_so101_finray(prim_path, cfg, translation=None, orientation=None, **kwargs):
        prim = inner(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
        apply(prim.GetStage(), str(prim.GetPath()))
        if PRB:
            add_prb(prim.GetStage(), str(prim.GetPath()))
            gj = prim.GetStage().GetPrimAtPath(f"{prim.GetPath()}/joints/gripper")
            if gj.IsValid():  # the blades meet at ~-17 deg: open the -12.5 deg workshop stop (user: fully closed)
                gj.CreateAttribute("physics:lowerLimit", __import__("pxr").Sdf.ValueTypeNames.Float).Set(PRB_GRIP_LO_DEG)
            _register_prb_contacts()  # after the workshop MODEL_INIT contact setup (registered at import)
        return prim

    return clone(_spawn_so101_finray)


def material_paths(arm: str) -> tuple[str, str]:
    """Per-env material prims of one arm's Fin-Ray parts (fixed side, moving side) for VisualMaterialCfg."""
    return (f"{{ENV_REGEX_NS}}/{arm}/gripper/FinRay/Looks/FinRayBlack",
            f"{{ENV_REGEX_NS}}/{arm}/moving_jaw_so101_v1/FinRay/Looks/FinRayBlack")


def material_cfg(path: str):
    from isaaclab.assets import VisualMaterialCfg

    return VisualMaterialCfg(prim_path=path, spawn=None, channels=("color", "roughness"))


def describe() -> str:
    return (f"WX_GRIPPER=finray mount={MOUNT} collide={COLLIDE} usd={USD_DIR} cam={tuple(round(v * 1000, 1) for v in CAM_POS)} mm "
            f"axis={CAM_Z} dfov={WRIST_DFOV}+-{WRIST_DFOV_J} fixed_tip={FIXED_TIP} moving_tip={MOVING_TIP} "
            f"q_touch={Q_TOUCH_DEG} deg (axis tilt {math.degrees(math.atan2(-CAM_Z[1], -CAM_Z[2])):.1f} deg from -z)")
