"""Photo backgrounds (user 11/20, VLA data): real lab / workshop / office / hall photos on walls and floor around the
table, a new set per episode (``WX_BG=<dir>`` holding ``wall/*.jpg`` and ``floor/*.jpg``, made by
``sim/vla/fetch_backgrounds.py`` from CC0 Poly Haven indoor panoramas).

Every env holds ``WX_BG_WALLS`` wall panels and ``WX_BG_FLOORS`` floor panels (kinematic, collision-free bodies, one
texture each, drawn per process from the pool with the run's SEED). Per episode each of the four sides (behind the
left arm, behind the right arm, beyond the table's far end, behind the camera) gets a random panel (or none, 15 %) at a
random distance / offset / yaw, and the floor a random photo tile (or the plain random-colour floor, 20 %); unused
panels wait 10 m under the floor. Needs a wide env spacing (``WX_ENV_SPACING`` >= 6) so neighbours stay hidden.
"""

from __future__ import annotations

import glob
import math
import os
import random

import torch

from isaaclab.utils.configclass import configclass

BG_DIR = os.environ.get("WX_BG", "")
ON = bool(BG_DIR)
N_WALL = int(os.environ.get("WX_BG_WALLS", "12")) if ON else 0
N_FLOOR = int(os.environ.get("WX_BG_FLOORS", "4")) if ON else 0
WALL_WH = (3.6, 2.03)   # m, 16:9 like the 1024 x 576 wall views
FLOOR_WH = (5.0, 5.0)
P_NO_WALL = float(os.environ.get("WX_BG_P_NONE", "0.15"))
P_NO_FLOOR = 0.2
_TEX: dict = {}


def textures() -> tuple[list[str], list[str]]:
    """This process's wall / floor photos (seeded draw from the pool)."""
    if not _TEX:
        rng = random.Random(int(os.environ.get("SEED", "0")) * 7919 + int(os.environ.get("WX_RANK", "0")))
        walls = sorted(glob.glob(os.path.join(BG_DIR, "wall", "*.jpg")))
        floors = sorted(glob.glob(os.path.join(BG_DIR, "floor", "*.jpg")))
        if ON and (len(walls) < N_WALL or len(floors) < N_FLOOR):
            raise RuntimeError(f"WX_BG={BG_DIR}: {len(walls)} walls / {len(floors)} floors, need {N_WALL} / {N_FLOOR}")
        _TEX["wall"] = rng.sample(walls, N_WALL) if ON else []
        _TEX["floor"] = rng.sample(floors, N_FLOOR) if ON else []
        print(f"WX_BG walls={[os.path.basename(p) for p in _TEX['wall']]} floors={[os.path.basename(p) for p in _TEX['floor']]}",
              flush=True)
    return _TEX["wall"], _TEX["floor"]


def _panel_usd(tex: str, w: float, h: float) -> str:
    """A w x h quad in its local XY plane (normal +z, image up = +y) with the photo as UsdPreviewSurface diffuse."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    out_dir = os.path.join(os.path.expanduser(os.environ.get("WX_BG_CACHE", "~/.cache/wx_bg")))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(tex))[0]}_{w:.2f}x{h:.2f}_mdl.usda")
    if os.path.exists(path):
        return path
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/Panel")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/Panel/quad")
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-w / 2, -h / 2, 0), Gf.Vec3f(w / 2, -h / 2, 0), Gf.Vec3f(w / 2, h / 2, 0),
                                      Gf.Vec3f(-w / 2, h / 2, 0)]))
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * 4))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-w / 2, -h / 2, 0), Gf.Vec3f(w / 2, h / 2, 0)]))
    stp = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    stp.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    # OmniPBR (MDL) with a diffuse texture, authored like the Isaac YCB props (the Newton renderer shows those textures;
    # a UsdPreviewSurface + UsdUVTexture network rendered plain grey)
    mat = UsdShade.Material.Define(st, "/Panel/Looks/photo")
    sh = UsdShade.Shader.Define(st, "/Panel/Looks/photo/Shader")
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.abspath(tex).replace("\\", "/")))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.9)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for name in ("surface", "displacement", "volume"):
        mat.CreateOutput(f"mdl:{name}", Sdf.ValueTypeNames.Token).ConnectToSource(out)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()
    return path


def _spawn_panel(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import UsdPhysics

    import isaaclab.sim as sim_utils

    usd = _panel_usd(cfg.tex, cfg.w, cfg.h)
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.1)
    child = prim.GetStage().DefinePrim(f"{prim_path}/panel", "Xform")
    child.GetReferences().AddReference(usd)
    return prim


def _cfg_cls():
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.sim.utils import clone

    @configclass
    class PanelSpawnCfg(SpawnerCfg):
        func = clone(_spawn_panel)
        tex: str = ""
        w: float = 1.0
        h: float = 1.0

    return PanelSpawnCfg


def scene_entries(room_z: float) -> dict:
    """RigidObjectCfg per panel, all parked 10 m under the floor (the reset event places them)."""
    from isaaclab.assets import RigidObjectCfg

    walls, floors = textures()
    C = _cfg_cls()
    out = {}
    for i, t in enumerate(walls):
        out[f"bg_wall{i}"] = RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/BgWall{i}", spawn=C(tex=t, w=WALL_WH[0], h=WALL_WH[1]),
                                            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, room_z - 10.0)))
    for i, t in enumerate(floors):
        out[f"bg_floor{i}"] = RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/BgFloor{i}", spawn=C(tex=t, w=FLOOR_WH[0], h=FLOOR_WH[1]),
                                             init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, room_z - 10.0)))
    return out


def _quat(yaw: torch.Tensor, pitch: float) -> torch.Tensor:
    """(n, 4) Rz(yaw) * Rx(pitch) in Isaac Lab 3's root-pose order x, y, z, w (as clutter_reset writes it)."""
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return torch.stack((cy * sp, sy * sp, sy * cp, cy * cp), -1)


def bg_reset(env, env_ids, room_z: float, desk_x=(-0.15, 0.45), desk_y=(-0.5, 0.75)) -> None:
    """Per episode: one random panel (or none) per side, a random floor photo (or none)."""
    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    n = len(ids)
    if n == 0 or not ON:
        return
    org = env.scene.env_origins[ids]

    def u(lo, hi):
        return torch.empty(n, device=dev).uniform_(lo, hi)

    cx = 0.5 * (desk_x[0] + desk_x[1])
    # side s: (centre x, centre y, facing yaw); the quad's normal after Rx(90 deg) is -y, Rz(yaw) turns it to face the table
    sides = [
        (cx + u(-0.6, 0.6), desk_y[1] + u(1.3, 2.1), torch.zeros(n, device=dev)),                 # far: faces -y
        (desk_x[0] - u(1.3, 2.1), u(-0.4, 0.9), torch.full((n,), math.pi / 2, device=dev)),     # left: faces +x
        (desk_x[1] + u(1.3, 2.1), u(-0.4, 0.9), torch.full((n,), -math.pi / 2, device=dev)),    # right: faces -x
        (cx + u(-0.6, 0.6), desk_y[0] - u(1.1, 1.9), torch.full((n,), math.pi, device=dev)),    # near: faces +y
    ]
    pick = torch.argsort(torch.rand(n, N_WALL, device=dev), -1)[:, :4]  # 4 distinct panels per env
    use = torch.rand(n, 4, device=dev) >= P_NO_WALL
    for i in range(N_WALL):
        pose = torch.zeros((n, 7), device=dev)
        pose[:, 2] = room_z - 10.0
        pose[:, 6] = 1.0
        for s, (x, y, yaw) in enumerate(sides):
            m = (pick[:, s] == i) & use[:, s]
            if not bool(m.any()):
                continue
            q = _quat(yaw + u(-0.15, 0.15), math.pi / 2)
            z = room_z + WALL_WH[1] / 2 + u(0.0, 0.25)
            new = torch.cat((torch.stack((x, y, z), -1), q), -1)
            pose = torch.where(m.unsqueeze(-1), new, pose)
        pose[:, :3] += org
        env.scene[f"bg_wall{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    fpick = torch.randint(0, N_FLOOR, (n,), device=dev)
    fuse = torch.rand(n, device=dev) >= P_NO_FLOOR
    for i in range(N_FLOOR):
        m = (fpick == i) & fuse
        pose = torch.zeros((n, 7), device=dev)
        pose[:, :3] = torch.stack((torch.full((n,), cx, device=dev) + u(-0.5, 0.5), u(-0.3, 0.6),
                                   torch.where(m, torch.full((n,), room_z + 0.004, device=dev),
                                               torch.full((n,), room_z - 10.0, device=dev))), -1)
        pose[:, 3:] = _quat(u(-math.pi, math.pi), 0.0)
        pose[:, :3] += org
        env.scene[f"bg_floor{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
