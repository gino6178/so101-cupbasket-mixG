"""Wrist-camera variant of BiTidy-CupBasket-SO101 for a deployable student (BiTidy-CupBasket-Wrist-SO101).

Same physics, layout sampling, rewards and success rule as ``cup_basket_env_cfg.CupBasketEnvCfg`` (imported, not
edited), plus
  * two wrist RGB cameras (``wrist_left`` / ``wrist_right``, ``WX_RES`` x ``WX_RES``) on each arm's gripper link at
    the asset's camera mount (``gripper/wowrobo_2MP_camera``), with a per-episode mount pose jitter;
  * an observation group ``coarse`` with exactly the layout of the teacher's ``policy`` group (163), but the vessel
    and basket poses replaced by what an overhead RGB camera gives (``Coarse``): per-episode calibration bias +
    temporally correlated 1-2 cm noise, 10 Hz refresh, freezes at the last value while an arm is over the vessel
    (occlusion) and at random drop-outs, orientation reduced to upright / lying (quantised tilt), no velocity, nest
    height from the known stack depth instead of the measured top vessel.
The teacher keeps reading the ``policy`` / ``critic`` groups (privileged), so DAgger labels are unchanged.

``WX_CAMS=0`` builds the same task without cameras (teacher / coarse-teacher baselines, no-image student).
"""

from __future__ import annotations

import json
import math
import os

import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply

from isaaclab_tutorial.tasks.place_vial import mdp
from isaaclab_tutorial.tasks.place_vial.config.so101.camera_env_cfg import _camera_renderer_cfg

from . import cup_basket_env_cfg as cb
from . import finray as _fr
from . import wx_bg as _bg
from . import wx_real as R
from .env_cfg import pad_center


def _f(name: str, default) -> float:
    return float(os.environ.get(name, default))


CAMS = os.environ.get("WX_CAMS", "1") == "1"
# WX_SYNTH=1: no cameras at all; the localisation is the synthetic error model of ``Coarse.update`` fitted to the fused
# top + wrist pipeline (fast RL / DAgger at thousands of envs); the other WX_REAL factors (PROP, LAT, PHYS) stay on.
SYNTH = os.environ.get("WX_SYNTH", "0") == "1"
TOP = (os.environ.get("WX_TOP", "0") == "1" or R.REAL) and not SYNTH  # coarse poses from the overhead RGB camera + perception (wx_top) instead of synthetic noise
RES = int(_f("WX_RES", 88))
FOCAL = _f("WX_FOCAL", 11.0)  # mm on a 20.955 mm aperture: ~87 deg horizontal FOV
HIDE_HOUSING = os.environ.get("WX_HIDE_HOUSING", "1") == "1"
MOUNT_POS = _f("WX_MOUNT_POS", 0.004)  # m, per-episode mount translation jitter (uniform +-)
MOUNT_ROT = math.radians(_f("WX_MOUNT_ROT_DEG", 4.0))
MOUNT_OFF = [float(v) for v in os.environ.get("WX_MOUNT_OFF", "0,0,0,0,0,0").split(",")]
"""Fixed wrist-camera mount change (11/18, mounting-sensitivity test), camera ROS frame (x right, y down, z forward
along the optical axis): dx, dy, dz [m], rx (tilt: + turns the optical axis toward -y, i.e. looks UP in the image), ry (pan: + looks right), rz (roll about the axis) [deg].
Applied to both wrist cameras on top of the nominal mount, before the per-episode jitter. ``WX_MOUNT_OFF_KNOWN=0``: the
wrist localisation keeps using the nominal (uncalibrated) pose; default 1 = re-calibrated after the change."""
MOUNT_OFF_KNOWN = os.environ.get("WX_MOUNT_OFF_KNOWN", "1") == "1"

# coarse overhead-camera model
SIG_XY = (_f("WX_SIG_LO", 0.01), _f("WX_SIG_HI", 0.02))  # per-episode noise std range (m)
SIG_Z = _f("WX_SIG_Z_SCALE", 0.6)  # z noise = this x xy noise
RHO = _f("WX_RHO", 0.7)  # AR(1) coefficient of the noise (per refresh)
BIAS = _f("WX_BIAS", 0.005)  # per-episode calibration bias std (m, xy)
BK_SIG, BK_BIAS = _f("WX_BK_SIG", 0.003), _f("WX_BK_BIAS", 0.006)
BK_YAW_SIG, BK_YAW_BIAS = _f("WX_BK_YAW_SIG", 0.03), _f("WX_BK_YAW_BIAS", 0.05)  # rad
HOLD = int(_f("WX_HOLD", 3))  # control steps per overhead refresh (30 Hz / 3 = 10 Hz)
ATTACH_XY = _f("WX_ATTACH_XY", 0.05)  # top-camera mode: grasp attachment radius (m)
HOLD_OFFSET = os.environ.get("WX_HOLD_OFFSET", "1") == "1"  # held vessel keeps its grasp-time offset from the pads
# deployable progress flags (WX_DEPLOY_FLAGS=1): thresholds looser than the privileged ones (estimates are ~1-2 cm off)
DF_OVER, DF_LIFT, DF_PLACE_Z, DF_CLEAR = _f("WX_DF_OVER", 0.03), _f("WX_DF_LIFT", 0.03), _f("WX_DF_PLACE_Z", 0.02), _f("WX_DF_CLEAR", 0.025)
OCC_XY, OCC_P = _f("WX_OCC_XY", 0.05), _f("WX_OCC_P", 0.6)  # arm over vessel: refresh dropped with prob OCC_P
FRZ_P, FRZ_LEN = _f("WX_FRZ_P", 0.004), (int(_f("WX_FRZ_MIN", 15)), int(_f("WX_FRZ_MAX", 60)))
TIP = _f("WX_TIP", 0.6)  # rad: tilt above this is reported as lying (90 deg), below as upright


# ---------------------------------------------------------------- coarse overhead-camera estimate


class Coarse:
    """Per-env coarse estimate of the 6 vessel poses and 3 basket poses, updated once per control step."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.n, self.dev, self.env = n, dev, env
        z = lambda *s: torch.zeros(*s, device=dev)  # noqa: E731
        self.bias, self.ar, self.pos = z(n, cb.N_OBJ, 3), z(n, cb.N_OBJ, 3), z(n, cb.N_OBJ, 3)
        self.quat = z(n, cb.N_OBJ, 4)
        self.quat[..., 3] = 1.0
        self.sig = z(n, 1, 1)
        self.frz = torch.zeros((n, cb.N_OBJ), dtype=torch.long, device=dev)
        self.bk_bias, self.bk_ar, self.bk = z(n, cb.N_BASKET, 3), z(n, cb.N_BASKET, 3), z(n, cb.N_BASKET, 3)
        self.phase = torch.randint(0, max(HOLD, 1), (n,), device=dev)
        self.init = torch.ones(n, dtype=torch.bool, device=dev)
        self.key = None
        self.top = None
        if TOP:
            from .wx_top import TopPerception

            self.top = TopPerception(env)
            self.init_top = torch.ones(n, dtype=torch.bool, device=dev)
        self.fuser = None
        from . import wx_fuse

        if self.top is not None and wx_fuse.FUSED:  # model-based top / wrist localisation + Kalman fusion
            self.fuser = wx_fuse.Fuser(self, env)
        self.reset(None)

    def reset(self, ids) -> None:
        ids = torch.arange(self.n, device=self.dev) if ids is None or isinstance(ids, slice) else torch.as_tensor(ids, device=self.dev).long()
        k = len(ids)
        if k == 0:
            return
        self.sig[ids] = torch.empty((k, 1, 1), device=self.dev).uniform_(*SIG_XY)
        b = torch.randn((k, cb.N_OBJ, 3), device=self.dev) * BIAS
        b[..., 2] = 0.0
        self.bias[ids] = b
        self.ar[ids] = 0.0
        self.frz[ids] = 0
        bb = torch.randn((k, cb.N_BASKET, 3), device=self.dev)
        self.bk_bias[ids] = bb * bb.new_tensor((BK_BIAS, BK_BIAS, BK_YAW_BIAS))
        self.bk_ar[ids] = 0.0
        self.init[ids] = True
        self.key = None
        if self.top is not None:
            self.top.reset(ids)
            self.init_top[ids] = True
        if getattr(self, "fuser", None) is not None:
            self.fuser.reset(ids)
            if R.WFUSE:  # the shared wrist lens / appearance / latency model starts its new episode with the env
                R.shared_wrist(self.env).reset(ids)

    @torch.no_grad()
    def update(self, env) -> None:
        key = int(env.common_step_counter)
        if key == self.key:
            return
        self.key = key
        n, dev = self.n, self.dev
        if self.fuser is not None:
            self.fuser.update(env, key)
            return
        if self.top is not None:
            self._update_top(env, key)
            return
        p = cb.objs_pos(env)
        q = cb.objs_quat(env)
        refresh = ((key + self.phase) % max(HOLD, 1) == 0).unsqueeze(-1).expand(n, cb.N_OBJ)
        # temporally correlated measurement noise (advances on refresh only)
        innov = torch.randn_like(self.ar) * self.sig * math.sqrt(1 - RHO * RHO)
        innov[..., 2] *= SIG_Z
        ar = torch.where(self.init.view(-1, 1, 1), torch.randn_like(self.ar) * self.sig * self.ar.new_tensor((1, 1, SIG_Z)),
                         RHO * self.ar + innov)
        self.ar = torch.where(refresh.unsqueeze(-1) | self.init.view(-1, 1, 1), ar, self.ar)
        meas = p + self.bias + self.ar
        # occlusion: an arm's pads over the vessel (within OCC_XY, above its origin) drop a refresh with prob OCC_P
        over = torch.zeros((n, cb.N_OBJ), dtype=torch.bool, device=dev)
        for arm in cb.ARMS:
            pad = pad_center(env, arm)
            dxy = torch.linalg.vector_norm(pad[:, None, :2] - p[..., :2], dim=-1)
            over |= (dxy < OCC_XY) & (pad[:, None, 2] > p[..., 2] + 0.02)
        drop = over & (torch.rand((n, cb.N_OBJ), device=dev) < OCC_P)
        start = (torch.rand((n, cb.N_OBJ), device=dev) < FRZ_P) & (self.frz == 0)
        self.frz = torch.where(start, torch.randint(FRZ_LEN[0], FRZ_LEN[1] + 1, (n, cb.N_OBJ), device=dev), (self.frz - 1).clamp(min=0))
        upd = (refresh & ~drop & (self.frz == 0)) | self.init.unsqueeze(-1)
        if SYNTH:  # as in the camera pipelines: a held vessel follows the pads (FK + grasp-time offset), see _attach_held
            valid = env.episode_length_buf >= 1
            if not hasattr(self, "held"):
                self.held = torch.zeros((n, cb.N_SLOT), dtype=torch.bool, device=dev)
            self.held &= valid.unsqueeze(-1)
            ar_ = torch.arange(n, device=dev)
            for s_ in range(cb.N_SLOT):
                upd[ar_, cb.slot_obj(env, s_)] &= ~self.held[:, s_] | self.init
        self.pos = torch.where(upd.unsqueeze(-1), meas, self.pos)
        # orientation: upright (identity) or lying along the measured direction (90 deg about the horizontal axis)
        ez = torch.zeros_like(p)
        ez[..., 2] = 1.0
        up = quat_apply(q.reshape(-1, 4), ez.reshape(-1, 3)).reshape(n, cb.N_OBJ, 3)
        h = torch.nn.functional.normalize(up[..., :2] + 1e-6, dim=-1)
        s2 = math.sqrt(0.5)
        lying = torch.stack((-h[..., 1] * s2, h[..., 0] * s2, torch.zeros_like(h[..., 0]), torch.full_like(h[..., 0], s2)), -1)
        upright = torch.zeros_like(lying)
        upright[..., 3] = 1.0
        qe = upright if SYNTH else torch.where((up[..., 2] < math.cos(TIP)).unsqueeze(-1), lying, upright)  # the real pipeline reports upright only
        self.quat = torch.where(upd.unsqueeze(-1), qe, self.quat)
        # baskets (static): bias + small correlated noise, refreshed at 10 Hz
        bk = cb.baskets(env)
        brefresh = refresh[:, :1].unsqueeze(-1) | self.init.view(-1, 1, 1)
        binn = torch.randn_like(self.bk_ar) * self.bk_ar.new_tensor((BK_SIG, BK_SIG, BK_YAW_SIG))
        self.bk_ar = torch.where(brefresh, RHO * self.bk_ar + math.sqrt(1 - RHO * RHO) * binn, self.bk_ar)
        self.bk = torch.where(brefresh, bk + self.bk_bias + self.bk_ar, self.bk)
        self.init[:] = False
        if SYNTH:
            self._attach_held(env)

    def _update_top(self, env, key: int) -> None:
        """Overhead camera perception (wx_top): one synchronous refresh every HOLD steps for all envs, plus a refresh
        as soon as a reset env has its first post-reset frame (episode step >= 1)."""
        from .wx_top import TIP_RATIO, VIS_MIN

        dev = self.dev
        t = env.episode_length_buf
        valid = t >= 1
        need = self.init_top & valid
        if not hasattr(self, "held"):
            self.held = torch.zeros((self.n, cb.N_SLOT), dtype=torch.bool, device=dev)
        self.held &= valid.unsqueeze(-1)
        if not (key % max(HOLD, 1) == 0 or bool(need.any())):
            self._attach_held(env)
            return
        m = self.top.measure(valid)
        vis = m["vis"]
        upd = valid.unsqueeze(-1) & ((vis > VIS_MIN) | (self.init_top.unsqueeze(-1) & (vis > 0.05)))
        for s_ in range(cb.N_SLOT):  # a vessel held by its arm follows the pads (FK), not the occluded camera view
            k = cb.slot_obj(env, s_)
            upd[torch.arange(self.n, device=dev), k] &= ~self.held[:, s_]
        bk, bk_ok = self.top.baskets(m, valid)
        self.bk = torch.where(bk_ok.unsqueeze(-1), bk, self.bk)
        xy = m["xy"]
        # diagnostics (gap ladder): replace parts of the camera estimate by the sim ground truth
        if os.environ.get("WX_DBG_TRUEBK") == "1":
            self.bk = cb.baskets(env).clone()
        if os.environ.get("WX_DBG_TRUEVES") == "1":
            xy = cb.objs_pos(env)[..., :2].clone()
            upd = valid.unsqueeze(-1).expand_as(upd).clone()
            for s_ in range(cb.N_SLOT):
                k = cb.slot_obj(env, s_)
                upd[torch.arange(self.n, device=dev), k] &= ~self.held[:, s_]
        # resting surface: basket floor inside an estimated basket footprint, else the table
        uv = cb.to_basket(self.bk.unsqueeze(1), xy.unsqueeze(2))  # (n, 6, 3, 2)
        inside = (uv.abs() < uv.new_tensor((cb.IN_L / 2, cb.IN_W / 2))).all(-1).any(-1)
        z = torch.where(inside, torch.full_like(xy[..., 0], cb.FLOOR_Z), torch.full_like(xy[..., 0], cb.TABLE_TOP))
        typ = cb.obj_type(dev)
        tipped = m["ratio"] > torch.where(typ == cb.CUP, TIP_RATIO[0], TIP_RATIO[1])
        a = m["axis"]
        s2 = math.sqrt(0.5)
        lying = torch.stack((-a[..., 1] * s2, a[..., 0] * s2, torch.zeros_like(a[..., 0]), torch.full_like(a[..., 0], s2)), -1)
        upright = torch.zeros_like(lying)
        upright[..., 3] = 1.0
        qe = torch.where(tipped.unsqueeze(-1), lying, upright)
        self.pos = torch.where(upd.unsqueeze(-1), torch.cat((xy, z.unsqueeze(-1)), -1), self.pos)
        # never seen this episode (hidden in a stack since the start): the zone centre of the basket the system put it
        # in (known from its own command history, cb state "loc"); table objects keep the last value
        self.seen = torch.where(valid.unsqueeze(-1), getattr(self, "seen", torch.zeros_like(upd)) | upd, torch.zeros_like(upd))
        loc = cb._state(env)["loc"]
        typ = cb.obj_type(dev).expand_as(loc)
        zc = cb.zone_center(self.bk.gather(
            1, loc.clamp(min=0).unsqueeze(-1).expand(-1, -1, 3)), typ)
        hid = ~self.seen & (loc >= 0) & valid.unsqueeze(-1)
        self.pos = torch.where(hid.unsqueeze(-1), torch.cat((zc, torch.full_like(zc[..., :1], cb.FLOOR_Z)), -1), self.pos)
        self.quat = torch.where(upd.unsqueeze(-1), qe, self.quat)
        self.tipped = torch.where(upd, tipped, getattr(self, "tipped", torch.zeros_like(tipped)))
        self._attach_held(env)
        self.top.account(m, upd, self.pos[..., :2], self.tipped, self.bk, valid)
        self.init_top &= ~valid
        self.init[:] = False


def _attach_held_impl(self, env) -> None:
    """Deployable grasp bookkeeping (gripper command + FK only): when an arm closes its gripper while its commanded
    vessel's estimate is within ATTACH_XY of its pads, the vessel is held until the gripper opens; while held its
    estimate is the pad centre minus the rim height, upright, updated every control step."""
    act = env.action_manager.action
    g = cb._geo_t(self.dev)
    ar = torch.arange(self.n, device=self.dev)
    if not hasattr(self, "hoff"):
        self.hoff = torch.zeros(self.n, cb.N_SLOT, 2, device=self.dev)
    for s_ in range(cb.N_SLOT):
        closed = act[:, 6 * s_ + 5] < 0
        k = cb.slot_obj(env, s_)
        pad = pad_center(env, cb.ARMS[s_])
        est = self.pos[ar, k]
        near = torch.linalg.vector_norm(est[:, :2] - pad[:, :2], dim=-1) < ATTACH_XY
        was = self.held[:, s_].clone()
        self.held[:, s_] = closed & cb.slot_active(env, s_) & (self.held[:, s_] | near)
        typ = cb.slot_type(env, s_)
        rim = g["rim"][typ]
        h = self.held[:, s_]
        xy = pad[:, :2]
        if HOLD_OFFSET:  # rim pinch: the vessel centre sits beside the pads; keep the grasp-time offset in the jaw frame
            jp = cb.jaw_points(env, cb.ARMS[s_])
            ex = torch.nn.functional.normalize((jp[1] - jp[0])[:, :2], dim=-1)
            ey = torch.stack((-ex[:, 1], ex[:, 0]), -1)
            d = est[:, :2] - pad[:, :2]
            loc = torch.stack(((d * ex).sum(-1), (d * ey).sum(-1)), -1)
            r = (g["r_top"][typ] + 0.01).unsqueeze(-1)
            loc = loc * (r / torch.linalg.vector_norm(loc, dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
            self.hoff[:, s_] = torch.where((h & ~was).unsqueeze(-1), loc, self.hoff[:, s_])
            xy = pad[:, :2] + self.hoff[:, s_, :1] * ex + self.hoff[:, s_, 1:] * ey
        newp = torch.cat((xy, (pad[:, 2] - rim).unsqueeze(-1)), -1)
        self.pos[ar, k] = torch.where(h.unsqueeze(-1), newp, est)
        if self.top is not None:  # keep the camera tracker's seed with the carried vessel (re-identification on release)
            self.top.c0[ar, k] = torch.where(h.unsqueeze(-1), pad[:, :2], self.top.c0[ar, k])
        up = torch.zeros_like(self.quat[ar, k])
        up[:, 3] = 1.0
        self.quat[ar, k] = torch.where(h.unsqueeze(-1), up, self.quat[ar, k])


Coarse._attach_held = _attach_held_impl


def coarse(env) -> Coarse:
    env = getattr(env, "unwrapped", env)
    if not hasattr(env, "_wx_coarse"):
        env._wx_coarse = Coarse(env)
    c = env._wx_coarse
    c.update(env)
    return c


def deploy_flags(env) -> torch.Tensor:
    """Progress flags (layout of ``cb.FLAGS``, 11) from deployable signals only: the coarse / fused estimate (what the
    policy sees), the grasp bookkeeping (gripper command + FK) and the commanded task. Sticky per episode like the
    privileged ones; other_moved is unknown (0). Computed once per control step."""
    env = getattr(env, "unwrapped", env)
    c = coarse(env)
    if getattr(c, "df_key", None) == c.key and hasattr(c, "dflags"):
        return c.dflags
    c.df_key = c.key
    v = _view(env)
    n, dev = env.num_envs, env.device
    t = env.episode_length_buf
    if not hasattr(c, "dflags"):
        c.dflags = torch.zeros(n, len(cb.FLAGS), device=dev)
        c.dref = torch.zeros(n, cb.N_OBJ, device=dev)
        c.dheld_n = torch.zeros(n, cb.N_SLOT, dtype=torch.long, device=dev)
    fresh = t <= 1
    c.dflags[fresh] = 0.0
    settling = t < cb.SETTLE_STEPS
    c.dref = torch.where(settling.unsqueeze(-1), v.pos[..., 2], c.dref)
    held = getattr(c, "held", torch.zeros(n, cb.N_SLOT, dtype=torch.bool, device=dev)) & ~settling.unsqueeze(-1)
    c.dheld_n = torch.where(held, c.dheld_n + 1, 0)
    g = cb._geo_t(dev)
    act = env.action_manager.action
    ar = torch.arange(n, device=dev)
    f = c.dflags.bool()
    new = torch.zeros_like(f)
    for s in range(cb.N_SLOT):
        k = cb.slot_obj(env, s)
        typ = cb.slot_type(env, s)
        p = v.pos[ar, k]
        stage = lambda name: f[:, 5 * s + cb._STAGES.index(name)]  # noqa: E731
        h = held[:, s]
        members = cb.stack_members(env, s)
        depth = members.sum(-1)
        top = torch.where(members, cb._state(env)["level"], -1).argmax(-1)
        top_p = cb._pick(v.pos, top)
        zc = cb.zone_center(cb._pick(v.bk, cb.command(env)[:, s, 1]), typ)
        axis = torch.where((depth > 0).unsqueeze(-1), top_p[:, :2], zc)
        gz = torch.where(depth > 0, top_p[:, 2] + g["pitch"][typ], torch.full_like(zc[:, 0], cb.FLOOR_Z))
        dxy = torch.linalg.vector_norm(p[:, :2] - axis, dim=-1)
        grasp = c.dheld_n[:, s] >= 3
        lift = stage("grasp") & h & (p[:, 2] > c.dref[ar, k] + DF_LIFT)
        over = stage("lift") & h & (dxy < DF_OVER)
        placed = stage("over") & (dxy < DF_OVER) & (p[:, 2] < gz + DF_PLACE_Z)
        opened = act[:, 6 * s + 5] >= 0
        pad = pad_center(env, cb.ARMS[s])
        rimz = p[:, 2] + g["rim"][typ]
        away = (torch.linalg.vector_norm(pad[:, :2] - p[:, :2], dim=-1) > g["r_top"][typ] + DF_CLEAR) | (pad[:, 2] > rimz + DF_CLEAR)
        released = stage("placed") & opened & ~h & away
        new[:, 5 * s: 5 * s + 5] = torch.stack((grasp, lift, over, placed, released), -1) & cb.slot_active(env, s).unsqueeze(-1)
    c.dflags = (f | new).float()
    if os.environ.get("WX_DF_STATS") == "1":  # agreement with the privileged flags (sim truth)
        tr = cb.progress(env).flags
        est = c.dflags.bool()
        if not hasattr(c, "dfs"):
            c.dfs = torch.zeros(4, len(cb.FLAGS), device=dev)  # tp, fp, fn, n
        c.dfs += torch.stack(((tr & est).sum(0), (~tr & est).sum(0), (tr & ~est).sum(0), torch.full_like(tr[0], n, dtype=torch.long))).float()
        c.dfs_k = getattr(c, "dfs_k", 0) + 1
        if c.dfs_k % 300 == 0:
            tp, fp, fn_ = c.dfs[0], c.dfs[1], c.dfs[2]
            out = {nm: (round(float(tp[i] / (tp[i] + fn_[i]).clamp(min=1)), 3), round(float(fp[i] / (tp[i] + fp[i]).clamp(min=1)), 3))
                   for i, nm in enumerate(cb.FLAGS[:10])}
            print("WX_DF_STATS recall,false_frac " + json.dumps(out), flush=True)
    return c.dflags


def coarse_reset(env, env_ids) -> None:
    env = getattr(env, "unwrapped", env)
    if not hasattr(env, "_wx_coarse"):
        env._wx_coarse = Coarse(env)
    env._wx_coarse.reset(env_ids)


class _Delayed:
    """View of a Coarse estimate delayed by a per-env number of control steps (top-camera latency)."""

    def __init__(self, c, env):
        n, dev = c.n, c.dev
        if not hasattr(c, "hist_pos"):
            c.hist_pos = c.pos.unsqueeze(0).repeat(5, 1, 1, 1)
            c.hist_quat = c.quat.unsqueeze(0).repeat(5, 1, 1, 1)
            c.hist_bk = c.bk.unsqueeze(0).repeat(5, 1, 1, 1)
            c.hist_key = None
            c.lat = torch.randint(2, 5, (n,), device=dev)
        if c.hist_key != c.key:
            c.hist_pos = torch.cat((c.pos.unsqueeze(0), c.hist_pos[:-1]), 0)
            c.hist_quat = torch.cat((c.quat.unsqueeze(0), c.hist_quat[:-1]), 0)
            c.hist_bk = torch.cat((c.bk.unsqueeze(0), c.hist_bk[:-1]), 0)
            new = env.episode_length_buf <= 1  # a new episode has no older estimates: use the current ones
            if bool(new.any()):
                c.hist_pos[:, new] = c.pos[new].unsqueeze(0)
                c.hist_quat[:, new] = c.quat[new].unsqueeze(0)
                c.hist_bk[:, new] = c.bk[new].unsqueeze(0)
                c.lat[new] = torch.randint(2, 5, (int(new.sum()),), device=dev)
            c.hist_key = c.key
        ar = torch.arange(n, device=dev)
        self.pos, self.quat, self.bk = c.hist_pos[c.lat, ar], c.hist_quat[c.lat, ar], c.hist_bk[c.lat, ar]


class _TruePose:
    """Diagnostics (``WX_DBG_TRUEPOSE``): the policy view with parts replaced by the sim truth.
    all = every vessel pose; held = the carried vessels' poses; quat = every vessel orientation."""

    def __init__(self, v, env, mode: str):
        parts = set(mode.split(","))  # combinable, e.g. "all,bk"; bk = true basket poses
        self.bk = cb.baskets(env).clone() if "bk" in parts else v.bk
        pos, quat = v.pos.clone(), v.quat.clone()
        tp, tq = cb.objs_pos(env), cb.objs_quat(env)
        if "all" in parts:
            pos, quat = tp.clone(), tq.clone()
        if "pos" in parts:  # true positions, estimated (upright / lying) orientations as in training
            pos = tp.clone()
        if "quat" in parts:
            quat = tq.clone()
        if "held" in parts:
            ar = torch.arange(env.num_envs, device=env.device)
            c = coarse(env)
            for s_ in range(cb.N_SLOT):
                k = cb.slot_obj(env, s_)
                h = c.held[:, s_].unsqueeze(-1) if hasattr(c, "held") else torch.zeros(env.num_envs, 1, dtype=torch.bool, device=env.device)
                pos[ar, k] = torch.where(h, tp[ar, k], pos[ar, k])
                quat[ar, k] = torch.where(h, tq[ar, k], quat[ar, k])
        if "depth" in parts:  # depth-camera emulation (11/17): what an overhead D435 depth localisation would give
            pos = self._depth(v, env, tp)
        if "heldpos" in parts:  # carried vessels' true positions only
            ar = torch.arange(env.num_envs, device=env.device)
            c = coarse(env)
            for s_ in range(cb.N_SLOT):
                k = cb.slot_obj(env, s_)
                h = c.held[:, s_].unsqueeze(-1) if hasattr(c, "held") else torch.zeros(env.num_envs, 1, dtype=torch.bool, device=env.device)
                pos[ar, k] = torch.where(h, tp[ar, k], pos[ar, k])
        self.pos, self.quat = pos, quat

    @staticmethod
    def _depth(v, env, tp):
        """``depth``: each vessel's true 3-D position + N(0, WX_DBG_DEPTH_SIG) (default 5 mm, the D435's depth error at
        ~1 m) while the overhead camera sees it; while an arm's pads are over it (within WX_DBG_DEPTH_OCC, default 8 cm,
        wider than the RGB occlusion model's OCC_XY: the arm's links shadow more than the pads) the last depth fix is kept, and a carried vessel keeps the pipeline's FK attachment. Refreshed once per control
        step (cached on the coarse estimator)."""
        c = coarse(env)
        if getattr(c, "_dkey", None) == c.key:
            return c._dout.clone()
        sig = float(os.environ.get("WX_DBG_DEPTH_SIG", "0.005"))
        occ = float(os.environ.get("WX_DBG_DEPTH_OCC", "0.08"))
        meas = tp + torch.randn_like(tp) * sig
        over = torch.zeros(tp.shape[:2], dtype=torch.bool, device=tp.device)
        for arm in cb.ARMS:
            pad = pad_center(env, arm)
            dxy = torch.linalg.vector_norm(pad[:, None, :2] - tp[..., :2], dim=-1)
            over |= (dxy < occ) & (pad[:, None, 2] > tp[..., 2] + 0.02)
        prev = getattr(c, "_dprev", None)
        fresh = (env.episode_length_buf <= 1).view(-1, 1)
        if prev is None or prev.shape != tp.shape:
            prev = meas
        prev = torch.where(fresh.unsqueeze(-1), meas, prev)
        out = torch.where(over.unsqueeze(-1), prev, meas)
        ar = torch.arange(env.num_envs, device=env.device)
        held = getattr(c, "held", None)
        if held is not None:
            for s_ in range(cb.N_SLOT):
                k = cb.slot_obj(env, s_)
                out[ar, k] = torch.where(held[:, s_].unsqueeze(-1), v.pos[ar, k], out[ar, k])
        c._dprev, c._dout, c._dkey = out, out, c.key
        return out.clone()


def _view(env):
    c = coarse(env)
    uenv = getattr(env, "unwrapped", env)
    # the fused estimate already applies every measurement with its own latency (wx_fuse)
    v = _Delayed(c, uenv) if R.on("LAT") and c.fuser is None else c
    from . import wx_fuse

    if wx_fuse.STATS and getattr(c, "stats_key", None) != c.key:
        c.stats_key = c.key
        if not hasattr(c, "fstats"):
            c.fstats = wx_fuse.FuseStats(uenv)
        c.fstats(uenv, v, c)
    mode = os.environ.get("WX_DBG_TRUEPOSE")
    if mode:
        return _TruePose(v, uenv, mode)
    return v


def coarse_scene(env) -> torch.Tensor:
    """Layout of ``cb.scene_state`` (54) from the coarse estimate."""
    c = _view(env)
    n = env.num_envs
    b = torch.cat((c.bk[..., :2], torch.cos(c.bk[..., 2:3]), torch.sin(c.bk[..., 2:3])), -1)
    o = torch.cat((c.pos, c.quat), -1)
    return torch.cat((o.reshape(n, -1), b.reshape(n, -1)), -1)


def coarse_relative(env) -> torch.Tensor:
    """Layout of ``cb.target_relative`` (18) from the coarse estimate; velocity unknown (zeros)."""
    return coarse_relative_from(env, _view(env))


def coarse_relative_from(env, c) -> torch.Tensor:
    g = cb._geo_t(env.device)
    parts = []
    for s in range(cb.N_SLOT):
        k = cb.slot_obj(env, s)
        typ = cb.slot_type(env, s)
        p, q = cb._pick(c.pos, k), cb._pick(c.quat, k)
        up = torch.zeros_like(p)
        up[:, 2] = g["rim"][typ]
        rim = p + quat_apply(q, up)
        members = cb.stack_members(env, s)
        depth = members.sum(-1)
        top = torch.where(members, cb._state(env)["level"], -1).argmax(-1)
        top_p = cb._pick(c.pos, top)
        zc = cb.zone_center(cb._pick(c.bk, cb.command(env)[:, s, 1]), typ)
        axis = torch.where((depth > 0).unsqueeze(-1), top_p[:, :2], zc)
        z = cb.FLOOR_Z + depth.float() * g["pitch"][typ]
        goal = torch.cat((axis, z.unsqueeze(-1)), -1)
        v = torch.cat((rim - pad_center(env, cb.ARMS[s]), goal - p, torch.zeros_like(p)), -1)
        parts.append(v * cb.slot_active(env, s).unsqueeze(-1).float())
    return torch.cat(parts, -1)


# ---------------------------------------------------------------- config


WSEG_COLLECT = os.environ.get("WX_WSEG_COLLECT") == "1"  # wrist-segmenter data: raw semantic ids on the wrist cameras


def _wrist(arm: str) -> CameraCfg:
    real = R.REAL
    focal = 20.955 / 2 / math.tan(math.radians(R.WRIST_RENDER_HFOV / 2)) if real else FOCAL
    kw = {}
    types = ["rgb"]
    rcfg = _camera_renderer_cfg()
    if WSEG_COLLECT:
        types.append("semantic_segmentation")
        kw["colorize_semantic_segmentation"] = False
        for name in ("newton_renderer", "default", "ovrtx"):
            r = getattr(rcfg, name, None)
            for flag in ("colorize_instance_segmentation", "colorize_semantic_segmentation"):
                if r is not None and hasattr(r, flag):
                    setattr(r, flag, False)
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{arm}/gripper/wowrobo_2MP_camera/pinhole",
        spawn=PinholeCameraCfg(focal_length=focal, horizontal_aperture=20.955, clipping_range=(0.005, 5.0)),
        offset=CameraCfg.OffsetCfg(convention="opengl"),
        data_types=types,
        width=R.WRIST_RENDER_W if real else RES,
        height=R.WRIST_RENDER_H if real else RES,
        update_period=0.0,
        update_latest_camera_pose=True,
        renderer_cfg=rcfg,
        background_color=(0.3, 0.3, 0.3),
        **kw,
    )


def _desk_visual():
    from isaaclab.assets import VisualMaterialCfg

    return VisualMaterialCfg(prim_path="{ENV_REGEX_NS}/Desk/geometry/material", spawn=None)


def _distractor(i: int, xy, size, color):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Distractor{i}",
                        spawn=sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(xy[0], xy[1], cb.TABLE_TOP + size[2] / 2)))


DESK_COLORS = ((0.86, 0.86, 0.83), (0.62, 0.50, 0.36), (0.36, 0.25, 0.16), (0.45, 0.45, 0.45), (0.07, 0.07, 0.07),
               (0.16, 0.19, 0.26), (0.55, 0.45, 0.35))  # white, light wood, dark wood, grey, black, dark mat, sim default

# ---------------------------------------------------------------- painted set (user 11/19, BITIDY_CB_PALETTE=paint)
# Black table cloth (drawn ~half the episodes; the other venues stay for robustness), black gripper jaws, random background
# clutter (WX_CLUTTER objects: on the table's far end and standing on a floor 72 cm under the table top, beyond the desk),
# a floor tile under each env (random colour) instead of the empty void, and the desk grown to the recommended table
# (far edge WX_DESK_FAR_Y). Vessel / basket colours are redrawn per episode around the paint colours (cb.PALETTE).
PAINT = cb.PAINT_MAT
if PAINT:
    DESK_COLORS = DESK_COLORS + ((0.012, 0.012, 0.012), (0.025, 0.025, 0.025), (0.04, 0.04, 0.04), (0.02, 0.02, 0.026),
                                 (0.06, 0.06, 0.06), (0.03, 0.028, 0.025), (0.015, 0.015, 0.02))
if cb.PALETTE == "paint9":  # user 11/20 day: the table is always the black cloth (shades of black only)
    DESK_COLORS = ((0.07, 0.07, 0.07), (0.012, 0.012, 0.012), (0.025, 0.025, 0.025), (0.04, 0.04, 0.04),
                   (0.02, 0.02, 0.026), (0.06, 0.06, 0.06), (0.03, 0.028, 0.025), (0.015, 0.015, 0.02))
if os.environ.get("WX_DESK_COLORS"):  # nvcomp-fixlay
    DESK_COLORS = tuple(tuple(float(_v) for _v in _c.split("/")) for _c in os.environ["WX_DESK_COLORS"].split(","))
GRIP_BLACK = os.environ.get("WX_GRIP_BLACK", "1" if PAINT else "0") == "1"
GRIP_PARTS = ("gripper/visuals/wrist_roll_follower_so101_v1", "moving_jaw_so101_v1/visuals/moving_jaw_so101_v1")
GRIP_MAT = "/World/Looks/GripBlack"
# Random arm colours (user 11/20; default with BITIDY_CB_PALETTE=random): every printed part except the jaws gets a
# per-arm material, redrawn per episode: 30 % black, 30 % white / light grey, 40 % any saturated colour.
ARM_RAND = os.environ.get("WX_ARM_RAND", "1" if cb.PALETTE in ("random", "paint9") else "0") == "1"
ARM_PARTS = ("base/visuals/base_motor_holder_so101_v1", "base/visuals/base_so101_v2",
             "base/visuals/waveshare_mounting_plate_so101_v2", "shoulder/visuals/motor_holder_so101_base_v1",
             "shoulder/visuals/rotation_pitch_so101_v1", "upper_arm/visuals/upper_arm_so101_v1",
             "lower_arm/visuals/under_arm_so101_v1", "lower_arm/visuals/motor_holder_so101_wrist_v1",
             "wrist/visuals/wrist_roll_pitch_so101_v2")
CLUTTER = int(_f("WX_CLUTTER", 20 if (PAINT and R.on("VIS")) else 0))
CLUTTER_HIDE = _f("WX_CLUTTER_HIDE", 0.25)  # per object and episode: left out (moved under the floor)
# User 11/23 (VLA generalisation, collection batch 2): a small clutter object lands on the workspace between the arms
# with probability WX_CLUTTER_WS (else the table's far end / floor as before), |y| <= WX_CLUTTER_WS_Y around the row.
CLUTTER_WS = _f("WX_CLUTTER_WS", 0.0)
CLUTTER_WS_Y = _f("WX_CLUTTER_WS_Y", 0.40)
DESK_FAR_Y = _f("WX_DESK_FAR_Y", 0.75 if CLUTTER else 0.0)
CLUTTER_GAP = 0.08  # m between a floor-standing clutter object and the desk's footprint
ROOM_Z = -0.72  # room floor (table top 0.032 is ~75 cm over it)
CLUTTER_PAL = ((0.83, 0.83, 0.83), (0.13, 0.04, 0.32), (0.46, 0.49, 0.51), (0.05, 0.4, 0.08), (0.9, 0.35, 0.02),
               (0.85, 0.3, 0.5), (0.4, 0.25, 0.12), (0.02, 0.02, 0.02), (0.2, 0.2, 0.2), (0.6, 0.55, 0.45), (0.0, 0.5, 0.5),
               (0.55, 0.1, 0.05), (0.7, 0.6, 0.1))
"""Clutter colour choices (odd clutter indices; even ones are uniform RGB): the basket paints (white / violet / silver)
on purpose, near-misses of the vessel paints (dark red, ochre), common household colours. The exact vessel paints are
left out of the choices: a small closed cylinder in the same red as a cup would be ambiguous even to a person."""


def _clutter_specs(n: int) -> list:
    import random

    rng = random.Random(1119)
    out = []
    for i in range(n):
        big = i >= round(0.6 * n)  # furniture-sized, stands on the floor beyond the table
        lo, hi = (0.12, 0.6) if big else (0.025, 0.14)
        kind = ("box", "cyl", "sphere", "box", "cone", "cyl")[i % 6]
        if kind == "box":
            dims = (rng.uniform(lo, hi), rng.uniform(lo, hi), rng.uniform(lo, hi))
            h = dims[2]
        elif kind == "sphere":
            dims = (rng.uniform(lo, hi) / 2,)
            h = 2 * dims[0]
        else:
            dims = (rng.uniform(lo, hi) / 2, rng.uniform(lo, 1.3 * hi))
            h = dims[1]
        e = math.hypot(dims[0], dims[1]) / 2 if kind == "box" else dims[0]  # horizontal reach from the centre (any yaw)
        out.append((kind, dims, h, big, e))
    return out


# Realistic clutter (user 11/19, default with the painted set): textured Isaac props instead of coloured primitives.
# Small household objects (YCB) stand on the table's far end, furniture-sized ones on the floor beyond the desk. Cups,
# bowls and mugs are left out on purpose (they would be the task's own object classes).
CLUTTER_REAL = os.environ.get("WX_CLUTTER_REAL", "1" if PAINT else "0") == "1"
_YCB = "YCB/Axis_Aligned/"
REAL_PROPS = tuple((_YCB + n + ".usd", False) for n in (
    "002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "006_mustard_bottle",
    "007_tuna_fish_can", "008_pudding_box", "009_gelatin_box", "010_potted_meat_can", "011_banana", "019_pitcher_base",
    "021_bleach_cleanser", "035_power_drill", "036_wood_block", "037_scissors", "040_large_marker", "051_large_clamp",
    "061_foam_brick")) + (
    ("Rubiks_Cube/rubiks_cube.usd", False),
    ("Sektion_Cabinet/sektion_cabinet_visuals.usd", True), ("Dolly/dolly.usd", True),
    ("PackingTable/props/SM_Crate_A08_Blue_01/SM_Crate_A08_Blue_01.usd", True),
    ("PackingTable/props/SM_Crate_A07_Yellow_01/SM_Crate_A07_Yellow_01.usd", True), ("KLT_Bin/small_KLT_visual.usd", True))
if CLUTTER_REAL and CLUTTER:
    CLUTTER = len(REAL_PROPS)
PROP_DIMS: dict = {}
"""Clutter index -> (height, horizontal reach) in m, measured when the prop is spawned (the reset reads it)."""


def _spawn_prop(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """A kinematic, collision-free rigid body holding a reference to an Isaac prop, scaled to metres and shifted so its
    bounding box's bottom centre is the body origin."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path

    local = retrieve_file_path(f"{ISAAC_NUCLEUS_DIR}/Props/{cfg.rel}")
    src = Usd.Stage.Open(local)
    mpu = UsdGeom.GetStageMetersPerUnit(src) or 1.0
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(src.GetDefaultPrim()).ComputeAlignedRange()
    lo, hi = rng.GetMin() * mpu, rng.GetMax() * mpu
    PROP_DIMS[cfg.idx] = (hi[2] - lo[2], math.hypot(hi[0] - lo[0], hi[1] - lo[1]) / 2)
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.1)
    child = stage.DefinePrim(f"{prim_path}/asset", "Xform")
    child.GetReferences().AddReference(local)
    xf = UsdGeom.Xformable(child)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(opSuffix="fit").Set(Gf.Vec3d(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    xf.AddScaleOp(opSuffix="fit").Set(Gf.Vec3f(mpu, mpu, mpu))
    return prim


def _prop_cfg_cls():
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
    from isaaclab.sim.utils import clone

    @configclass
    class PropSpawnCfg(SpawnerCfg):
        func = clone(_spawn_prop)
        rel: str = ""
        idx: int = 0

    return PropSpawnCfg


CLUTTER_SPECS = [("prop", (), 0.0, big, 0.0) for _, big in REAL_PROPS] if (CLUTTER_REAL and CLUTTER) else _clutter_specs(CLUTTER)


def _clutter(i: int):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    if CLUTTER_REAL:
        return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Clutter{i}", spawn=_prop_cfg_cls()(rel=REAL_PROPS[i][0], idx=i),
                              init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, ROOM_Z - 2.0)))
    kind, dims = CLUTTER_SPECS[i][:2]
    kw = dict(rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
              collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
              mass_props=sim_utils.MassCfg(mass=0.1),
              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5), roughness=0.5))
    if kind == "box":
        spawn = sim_utils.CuboidCfg(size=dims, **kw)
    elif kind == "sphere":
        spawn = sim_utils.SphereCfg(radius=dims[0], **kw)
    elif kind == "cyl":
        spawn = sim_utils.CylinderCfg(radius=dims[0], height=dims[1], axis="Z", **kw)
    else:
        spawn = sim_utils.ConeCfg(radius=dims[0], height=dims[1], axis="Z", **kw)
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Clutter{i}", spawn=spawn,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, ROOM_Z - 2.0)))


def _vis_mat(path: str):
    from isaaclab.assets import VisualMaterialCfg

    return VisualMaterialCfg(prim_path=path, spawn=None)


def _floor():
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/RoomFloor",
                        spawn=sim_utils.CuboidCfg(size=(ENV_SPACING, ENV_SPACING, 0.02),
                                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.38, 0.35))),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.17, 0.0, ROOM_Z - 0.01)))


def _grip_mat():
    import isaaclab.sim as sim_utils
    from isaaclab.assets import VisualMaterialCfg

    return VisualMaterialCfg(prim_path=GRIP_MAT, spawn=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.03, 0.03, 0.03), roughness=0.55))


def _sample_palette(k: int, dev) -> torch.Tensor:
    """(k, 9, 3) sRGB-ish colours, one per object (vessels 0-5, baskets 0-2), all pairwise >= 0.2 apart in RGB.
    60 %: the user's nine paints in a random assignment (WX_PAL_FIXED=1: in the fixed order of cb.PAINT_NAMES);
    40 %: random colours, mostly saturated (hue uniform), 20 % neutral (white / grey), never near-black."""
    paints = torch.tensor([cb.PAINT_SRGB[nm] for nm in cb.PAINT_NAMES], device=dev)
    if os.environ.get("WX_PAL_FIXED") == "1":
        return paints.expand(k, -1, -1).clone()
    perm = torch.argsort(torch.rand(k, 9, device=dev), -1)
    out_p = paints[perm]
    use_p = torch.rand(k, device=dev) < 0.6
    out = torch.empty(k, 9, 3, device=dev)
    todo = torch.arange(k, device=dev)
    for _ in range(50):
        m = len(todo)
        if m == 0:
            break
        h = torch.rand(m, 9, device=dev)
        sat = torch.where(torch.rand(m, 9, device=dev) < 0.2, torch.rand(m, 9, device=dev) * 0.08,
                          torch.empty(m, 9, device=dev).uniform_(0.35, 1.0))
        val = torch.empty(m, 9, device=dev).uniform_(0.4, 1.0)
        i6 = (h * 6).floor()
        f = h * 6 - i6
        p_, q_, t_ = val * (1 - sat), val * (1 - f * sat), val * (1 - (1 - f) * sat)
        i6 = i6.long() % 6
        r = torch.stack((val, q_, p_, p_, t_, val), -1).gather(-1, i6.unsqueeze(-1)).squeeze(-1)
        g = torch.stack((t_, val, val, q_, p_, p_), -1).gather(-1, i6.unsqueeze(-1)).squeeze(-1)
        b = torch.stack((p_, p_, t_, val, val, q_), -1).gather(-1, i6.unsqueeze(-1)).squeeze(-1)
        c = torch.stack((r, g, b), -1)
        dmat = (c.unsqueeze(1) - c.unsqueeze(2)).norm(dim=-1) + 10 * torch.eye(9, device=dev)
        ok = dmat.flatten(1).min(-1).values >= 0.2
        if _ == 49:
            ok[:] = True
        out[todo[ok]] = c[ok]
        todo = todo[~ok]
    return torch.where(use_p.view(k, 1, 1), out_p, out)


def palette_reset(env, env_ids) -> None:
    """BITIDY_CB_PALETTE=random: new colours per episode, one per object (palette entry i = vessel i, 6 + j = basket j).
    The registry gets the nominal colour; the rendered paint is that colour with saturation 0.55-1.1x, hue +-10 deg,
    brightness 0.8-1.15x, then ** gamma (1.0 .. 2.2): the segmenter must cope with a dictionary colour that is a bit off
    or washed out. Registered in env._wx_palreg, refined online from the top masks."""
    from .wx_seg import jitter_palette
    from .wx_seg import PaletteRegistry

    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    k = len(ids)
    if k == 0:
        return
    pal = _sample_palette(k, dev)
    if getattr(env, "_wx_palreg", None) is None:
        env._wx_palreg = PaletteRegistry(env.scene.num_envs, dev)
    env._wx_palreg.set(ids, pal)
    mats = [env.scene[f"obj{i}_visual"] for i in range(cb.N_OBJ)] + [env.scene[f"basket{j}_visual"] for j in range(cb.N_BASKET)]
    src = jitter_palette(pal, sat=(0.55, 1.1), hue_deg=10.0) * torch.empty(k, 9, 1, device=dev).uniform_(0.8, 1.15)
    gam = torch.empty(k, 9, 1, device=dev).uniform_(1.0, 2.2)
    col = src.clamp(1e-3, 1).pow(gam)  # (k, 9, 3) diffuse
    env.sim.render_context.write_visual_materials(mats, {"color": col.permute(1, 0, 2).contiguous()}, ids)
    # Registration = what the camera sees (as on the robot, where the dictionary is measured in D435 frames): the renderer
    # shows a diffuse d as ~0.9 * d ** (1 / 2.2) (desk check), plus a registration error (saturation 0.8-1.2x, hue
    # +-6 deg, brightness 0.9-1.1x). 11/20 05:10: registering the nominal paint value instead (up to d ** 2.2 off)
    # left the colour-registered segmenter lost -> 0 % success.
    seen = 0.9 * col.clamp(1e-4, 1).pow(1 / 2.2)
    reg = jitter_palette(seen, sat=(0.8, 1.2), hue_deg=6.0) * torch.empty(k, 9, 1, device=dev).uniform_(0.9, 1.1)
    env._wx_palreg.set(ids, reg.clamp(0, 1))


def paint9_reset(env, env_ids) -> None:
    """BITIDY_CB_PALETTE=paint9: the fixed paint colours, redrawn per episode. One gamma per env (1.0 .. 2.2: camera
    response / exposure, shared by every object, so the paints keep their order in lightness: pink stays lighter than
    red) plus per object a paint error: gamma +-0.15, saturation 0.6-1.1x (thin or washed-out paint), hue +-8 deg,
    brightness 0.85-1.12x. Image-space exposure / colour cast come on top (wx_real TopAug)."""
    from .wx_seg import jitter_palette

    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    k = len(ids)
    if k == 0:
        return
    pal = torch.tensor(cb.OBJ_SRGB + cb.BASKET_SRGB, device=dev).expand(k, -1, -1)
    _sat = tuple(float(_v) for _v in os.environ.get("WX_PAINT_SAT", "0.6,1.1").split(","))  # nvcomp-reallay
    _pe = lambda n_, d_: [float(_v) for _v in os.environ.get(n_, d_).split(",")]  # nvcomp-fixlay
    _gm, _gj, _hu, _va = _pe("WX_PAINT_GAMMA", "1.0,2.2"), _pe("WX_PAINT_GJ", "0.15")[0], _pe("WX_PAINT_HUE", "8.0")[0], _pe("WX_PAINT_VAL", "0.85,1.12")
    src = jitter_palette(pal.clone(), sat=_sat, hue_deg=_hu) * torch.empty(k, 9, 1, device=dev).uniform_(_va[0], _va[1])
    gam = torch.empty(k, 1, 1, device=dev).uniform_(_gm[0], _gm[1]) + torch.empty(k, 9, 1, device=dev).uniform_(-_gj, _gj)
    col = src.clamp(1e-3, 1).pow(gam)
    mats = [env.scene[f"obj{i}_visual"] for i in range(cb.N_OBJ)] + [env.scene[f"basket{j}_visual"] for j in range(cb.N_BASKET)]
    env.sim.render_context.write_visual_materials(mats, {"color": col.permute(1, 0, 2).contiguous()}, ids)


def palette_register_paint(env, env_ids) -> None:
    """WX_PALREG=1 with BITIDY_CB_PALETTE=paint: register the user's paints (as on the robot, a fixed colour dictionary)."""
    from .wx_seg import PaletteRegistry

    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    if getattr(env, "_wx_palreg", None) is None:
        env._wx_palreg = PaletteRegistry(env.scene.num_envs, dev)
    pal = torch.tensor(cb.OBJ_SRGB + cb.BASKET_SRGB, device=dev)
    env._wx_palreg.set(ids, pal.expand(len(ids), -1, -1))


def _arm_mat(arm: str):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import VisualMaterialCfg

    return VisualMaterialCfg(prim_path=f"{{ENV_REGEX_NS}}/{arm}/ArmPaint",
                             spawn=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.4, 0.1), roughness=0.6))


def arm_color_reset(env, env_ids) -> None:
    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    k = len(ids)
    if k == 0:
        return
    r = torch.rand(2, k, 1, device=dev)
    black = torch.empty(2, k, 1, device=dev).uniform_(0.01, 0.06).expand(-1, -1, 3)
    white = torch.empty(2, k, 1, device=dev).uniform_(0.55, 0.9).expand(-1, -1, 3)
    color = torch.rand(2, k, 3, device=dev)
    color = color / color.max(-1, keepdim=True).values.clamp(min=1e-3) * torch.empty(2, k, 1, device=dev).uniform_(0.3, 0.9)
    col = torch.where(r < 0.3, black, torch.where(r < 0.6, white, color)).contiguous()
    if os.environ.get("WX_ARM_COLORS"):  # nvcomp-armcol
        _c = torch.tensor([[float(_v) for _v in _x.split("/")] for _x in os.environ["WX_ARM_COLORS"].split(",")], device=dev)
        col = _c.unsqueeze(1).expand(-1, k, -1).contiguous()
    env.sim.render_context.write_visual_materials([env.scene["arm_paint_left"], env.scene["arm_paint_right"]],
                                                  {"color": col}, ids)


def clutter_reset(env, env_ids) -> None:
    """Per episode: every clutter object to a random spot (table far end for the small ones, else the floor beyond the
    desk), random yaw, or hidden under the floor."""
    env = getattr(env, "unwrapped", env)
    dev = env.device
    ids = torch.arange(env.scene.num_envs, device=dev) if env_ids is None or isinstance(env_ids, slice) else env_ids
    n = len(ids)
    if n == 0:
        return
    origins = env.scene.env_origins[ids]
    def u(lo, hi):  # a range that cannot fit (a big prop's table slot, never picked) collapses to its middle
        if lo >= hi:
            lo = hi = (lo + hi) / 2
        return torch.empty(n, device=dev).uniform_(lo, hi + 1e-6)
    far = DESK_FAR_Y if DESK_FAR_Y > 0 else 0.4
    x0, x1 = _desk_x()  # desk x extent (its far end is ``far``); objects keep CLUTTER_GAP off its footprint
    g = CLUTTER_GAP
    near = 0.44 if not cb.SLIDE else max(0.44, _slide_desk()[3] + 0.02)  # table clutter starts beyond the stages
    for i, (_, _, h, big, e) in enumerate(CLUTTER_SPECS):
        if CLUTTER_REAL:
            h, e = PROP_DIMS.get(i, (0.1, 0.1))
        # regions: 0 table far end (small only), 1 floor behind the table, 2 floor left, 3 floor right
        r = torch.rand(n, device=dev)
        region = torch.where(r < 0.5, 1, torch.where(r < 0.75, 2, 3)) if big else \
            torch.where(r < 0.6, 0, torch.where(r < 0.8, 1, torch.where(r < 0.9, 2, 3)))
        if CLUTTER_WS > 0 and not big:  # region 4: on the workspace between the arms (the oracle's keep-out hides
            # whatever stands near a vessel, basket, rack, rail or arm path)
            region = torch.where(torch.rand(n, device=dev) < CLUTTER_WS, 4, region)
        wx0, wx1 = cb.LEFT_BASE[0] + 0.12 + e, cb.FACING_X - 0.12 - e
        x = torch.stack((u(x0 + e, x1 - e), u(-0.8, 1.15), u(x0 - g - e - 0.5, x0 - g - e), u(x1 + g + e, x1 + g + e + 0.5),
                         u(wx0, wx1)), -1)
        y = torch.stack((u(near + e, max(far - e, near + e + 1e-3)), u(far + g + e, far + g + e + 1.0), u(-0.3, 1.5),
                         u(-0.3, 1.5), u(-CLUTTER_WS_Y + e, CLUTTER_WS_Y - e)), -1)
        pick = region.unsqueeze(-1)
        pose = torch.zeros((n, 7), device=dev)
        pose[:, 0] = x.gather(1, pick).squeeze(-1)
        pose[:, 1] = y.gather(1, pick).squeeze(-1)
        pose[:, 2] = torch.where((region == 0) | (region == 4), cb.TABLE_TOP, ROOM_Z) + h / 2
        pose[:, 2] = torch.where(torch.rand(n, device=dev) < CLUTTER_HIDE, ROOM_Z - 2.0, pose[:, 2])
        yaw = u(-math.pi, math.pi)
        pose[:, 5], pose[:, 6] = torch.sin(yaw / 2), torch.cos(yaw / 2)
        pose[:, :3] += origins
        env.scene[f"clutter{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)


def _top_cam():
    from .wx_top import top_camera_cfg

    return top_camera_cfg()


# D435 stand (wx_stand): 3030 post + T foot + printed bracket (stop tab on the post's top end) + camera dummy, visual
# only (no collision), placed from the top camera's nominal pose. Default on for WX_TOP_POSE=D435 / D435S. The desk grows to
# hold the foot, and env_spacing grows so a neighbour's stand does not stand right behind the workspace in the image.
# With CALIB the rendered camera moves up to +-3 cm per axis while the stand stays put; the bracket parts the moved eye
# could end up inside (arm, platform, D435 body) are then left out (Newton ray tracing ignores the near clip plane).
STAND = TOP and os.environ.get("WX_STAND", "1" if R.REAL and R.TOP_POSE.startswith("D435") else "0") == "1"
ENV_SPACING = _f("WX_ENV_SPACING", 2.0 if STAND else 1.2)
STAND_MARGIN = 0.03  # desk margin around the stand's foot (m)


def _stand_layout():
    from . import wx_stand

    return wx_stand.layout(R.TOP_EYE, R.TOP_LOOK)


def _stand_part(name: str):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from . import wx_stand

    lay = _stand_layout()
    part = {p[0]: p for p in lay["parts"]}[name]
    if R.on("CALIB") and wx_stand.reachable_by_eye(lay, part):
        return None
    _, c, q, size, rgb, _ = part
    return AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/Stand{name}",
                        spawn=sim_utils.CuboidCfg(size=size, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=c, rot=(q[1], q[2], q[3], q[0])))  # Isaac Lab 3: xyzw


# User-drawn D435 bracket (DZ V03, 11/19): WX_STAND_BRACKET=<usda> (cad/dz_usd.py, from the DZ STL) replaces wx_stand's
# box bracket (cap, cheeks, clamp plate, arm, platform, back plate); placed at the post top, turned by the stand heading.
# Like the box parts it is left out under CALIB (the displaced eye could end up inside it).
STAND_BRACKET = os.environ.get("WX_STAND_BRACKET", "")
_BOX_BRACKET = ("Cap", "CheekL", "CheekR", "Plate", "Arm", "Platform", "Back")


def _stand_bracket():
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from . import wx_stand

    if not os.path.exists(STAND_BRACKET):
        raise FileNotFoundError(f"WX_STAND_BRACKET={STAND_BRACKET} not found (build it with cad/dz_usd.py)")
    if R.on("CALIB"):
        print("[wx] WX_STAND_BRACKET: left out under CALIB (the camera may move into it)", flush=True)
        return None
    lay = _stand_layout()
    if abs(lay["pitch_deg"] - 43.7) > 0.5:
        raise ValueError(f"the DZ bracket is fixed at 43.7 deg, the top camera is at {lay['pitch_deg']:.1f} deg")
    hr, h = lay["hr"], lay["h"]
    w, x, y, z = wx_stand.quat_from_axes(hr, h, (0.0, 0.0, 1.0))
    pos = (*lay["post_xy"], lay["post_top"])
    print(f"[wx] WX_STAND_BRACKET {STAND_BRACKET} at post top {tuple(round(v, 4) for v in pos)}", flush=True)
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/StandDZ", spawn=sim_utils.UsdFileCfg(usd_path=STAND_BRACKET),
                        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=(x, y, z, w)))  # Isaac Lab 3: xyzw


# 底座02 (11/18): the new SO-101 base F:\RoboticArm_AGV\arm\底座02.stl with its screwed-on AprilTag label (cad/base,
# make_usd.py), as visual meshes under each arm's base link (so they follow the per-episode base placement). WX_BASE02=1,
# WX_BASE02_DIR = the folder with base02_L.usda / base02_R.usda (default: the repo's cad/base/usd next to sim/).
BASE02 = os.environ.get("WX_BASE02", "0") == "1"


def _base02(arm: str, side: str):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    d = os.environ.get("WX_BASE02_DIR", "")
    path = os.path.join(d, f"base02_{side}.usda")
    if not os.path.exists(path):
        raise FileNotFoundError(f"WX_BASE02=1 needs {path} (set WX_BASE02_DIR; build with cad/base/make_usd.py)")
    return AssetBaseCfg(prim_path=f"{{ENV_REGEX_NS}}/{arm}/base/Base02", spawn=sim_utils.UsdFileCfg(usd_path=path))


# T8 slide stage V10 (user 11/22, BITIDY_CB_SLIDE=1): the stage bodies / carriages are spawned and posed by cb
# (cup_basket_env_cfg); here the desk grows so both stages stand on it, and the table clutter keeps off them.
SLIDE_REACH = (-0.298, 0.422)  # stage extent along the robot x axis (m; tag plaques -400..320 mm)
SLIDE_BACK = 0.158  # stage extent behind the base link origin (+y_r, back legs at y_s = -125 mm)


def _slide_desk():
    """Desk (x0, x1, y0, y1) that holds both slide stages at any base placement (axis-aligned, 2 cm margin)."""
    back = SLIDE_BACK + cb.BASE_BACK + cb.BASE_JITTER + 0.42 * math.sin(cb.BASE_YAW) + 0.02
    side = max(abs(SLIDE_REACH[0]), abs(SLIDE_REACH[1])) + cb.BASE_SIDE + cb.BASE_JITTER + 0.02
    return cb.LEFT_BASE[0] - back, cb.FACING_X + back, -side, side


def _desk_x() -> tuple[float, float]:
    """Desk x extent (for the clutter around it)."""
    if cb.SLIDE:
        x0, x1, _, _ = _slide_desk()
        return min(-0.15, x0), max(0.45, x1)
    return -0.15, 0.45


def _stand_footprint():
    """xy bounds (x0, x1, y0, y1) of the stand's foot bars (axis-aligned boxes of their rotated corners)."""
    xs, ys = [], []
    for name, c, q, size, _, _ in _stand_layout()["parts"]:
        if not name.startswith("Foot"):
            continue
        w, x, y, z = q
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        for sx in (-1, 1):
            for sy in (-1, 1):
                dx, dy = sx * size[0] / 2, sy * size[1] / 2
                xs.append(c[0] + dx * math.cos(yaw) - dy * math.sin(yaw))
                ys.append(c[1] + dx * math.sin(yaw) + dy * math.cos(yaw))
    return min(xs), max(xs), min(ys), max(ys)


@configclass
class WristSceneCfg(cb.CupBasketSceneCfg):
    if CAMS:
        wrist_left = _wrist("robot_left")
        wrist_right = _wrist("robot_right")
    if TOP:
        top_cam = _top_cam()
    if R.on("VIS"):
        desk_visual = _desk_visual()
        if os.environ.get("WX_DISTRACTORS", "1") == "1":  # fixed visual boxes; off for the MuJoCo replay (in the way)
            distractor0 = _distractor(0, (0.40, 0.385), (0.09, 0.05, 0.04), (0.92, 0.78, 0.10))  # yellow box
            distractor1 = _distractor(1, (-0.08, -0.39), (0.12, 0.07, 0.02), (0.93, 0.93, 0.93))  # white box / paper
            distractor2 = _distractor(2, (0.05, 0.385), (0.06, 0.06, 0.08), (0.45, 0.25, 0.55))  # purple tin
        if CLUTTER:
            room_floor = _floor()
            room_floor_visual = _vis_mat("{ENV_REGEX_NS}/RoomFloor/geometry/material")
            locals().update({f"clutter{i}": _clutter(i) for i in range(CLUTTER)})
            if not CLUTTER_REAL:
                locals().update({f"clutter{i}_visual": _vis_mat(f"{{ENV_REGEX_NS}}/Clutter{i}/geometry/material")
                                 for i in range(CLUTTER)})
        if _bg.ON:  # photo walls / floors (WX_BG, VLA data)
            locals().update(_bg.scene_entries(ROOM_Z))
        if PAINT:
            locals().update({f"obj{i}_visual": _vis_mat(f"{{ENV_REGEX_NS}}/Obj{i}/Looks/paint") for i in range(cb.N_OBJ)})
            locals().update({f"basket{j}_visual": _vis_mat(f"{{ENV_REGEX_NS}}/Basket{j}/Looks/paint")
                             for j in range(cb.N_BASKET)})
    if GRIP_BLACK:
        grip_black = _grip_mat()
    if _fr.ON and os.environ.get("WX_FINRAY_PAINT", "0") == "1":  # per-env Fin-Ray material writes (det_record)
        finray_paint_lf, finray_paint_lm = (_fr.material_cfg(p) for p in _fr.material_paths("robot_left"))
        finray_paint_rf, finray_paint_rm = (_fr.material_cfg(p) for p in _fr.material_paths("robot_right"))
    if ARM_RAND:
        arm_paint_left = _arm_mat("robot_left")
        arm_paint_right = _arm_mat("robot_right")
    if STAND:
        stand_post = _stand_part("Post")
        stand_foot_x = _stand_part("FootX")
        stand_foot_y = _stand_part("FootY")
        if STAND_BRACKET:
            stand_bracket = _stand_bracket()
        else:
            stand_cap = _stand_part("Cap")
            stand_cheek_l = _stand_part("CheekL")
            stand_cheek_r = _stand_part("CheekR")
            stand_plate = _stand_part("Plate")
            stand_arm = _stand_part("Arm")
            stand_platform = _stand_part("Platform")
            stand_back = _stand_part("Back")
        stand_d435 = _stand_part("D435")
    if BASE02:
        base02_left = _base02("robot_left", "L")
        base02_right = _base02("robot_right", "R")

    def __post_init__(self):
        sp = getattr(super(), "__post_init__", None)
        if sp is not None:
            sp()
        if cb.SLIDE:  # grow the desk so both slide stages stand on it
            sx, sy, sz = self.desk.spawn.size
            px, py, pz = self.desk.init_state.pos
            dx0, dx1, dy0, dy1 = _slide_desk()
            x0, x1 = min(px - sx / 2, dx0), max(px + sx / 2, dx1)
            y0, y1 = min(py - sy / 2, dy0), max(py + sy / 2, dy1)
            self.desk.spawn.size = (x1 - x0, y1 - y0, sz)
            self.desk.init_state.pos = ((x0 + x1) / 2, (y0 + y1) / 2, pz)
        if STAND:  # grow the desk (axis-aligned) so it holds the stand's foot
            sx, sy, sz = self.desk.spawn.size
            px, py, pz = self.desk.init_state.pos
            fx0, fx1, fy0, fy1 = _stand_footprint()
            x0, x1 = min(px - sx / 2, fx0 - STAND_MARGIN), max(px + sx / 2, fx1 + STAND_MARGIN)
            y0, y1 = min(py - sy / 2, fy0 - STAND_MARGIN), max(py + sy / 2, fy1 + STAND_MARGIN)
            self.desk.spawn.size = (x1 - x0, y1 - y0, sz)
            self.desk.init_state.pos = ((x0 + x1) / 2, (y0 + y1) / 2, pz)
        if DESK_FAR_Y > 0:  # the far end of the recommended table (clutter stands there)
            sx, sy, sz = self.desk.spawn.size
            px, py, pz = self.desk.init_state.pos
            y0, y1 = py - sy / 2, max(py + sy / 2, DESK_FAR_Y)
            self.desk.spawn.size = (sx, y1 - y0, sz)
            self.desk.init_state.pos = (px, (y0 + y1) / 2, pz)
        if GRIP_BLACK or ARM_RAND:  # jaws black (fixed jaw = wrist_roll_follower part, moving jaw); arm parts own paint
            for arm in (self.robot_left, self.robot_right):
                bind = {p: GRIP_MAT for p in GRIP_PARTS} if GRIP_BLACK else {}
                if ARM_RAND:
                    bind.update({p: "./ArmPaint" for p in ARM_PARTS})
                arm.spawn = arm.spawn.replace(visual_material_bindings=bind)
        if _fr.ON:  # WX_GRIPPER=finray: Fin-Ray jaws / blades + the user's wrist camera mount (sim/bimanual/finray.py)
            for arm in (self.robot_left, self.robot_right):
                arm.spawn = arm.spawn.replace(func=_fr.spawn_wrapper(arm.spawn.func))
                if _fr.PRB:  # soft (segmented spring) Fin-Ray blades: their hinges get a passive spring actuator
                    act = dict(arm.actuators)
                    act["finray_blades"] = _fr.prb_actuator_cfg()
                    arm.actuators = act
            print("[wx] " + _fr.describe(), flush=True)
        # semantic labels for the segmenter's ground truth (Newton segmentation only reports labelled prims)
        for i in range(cb.N_OBJ):
            getattr(self, f"obj{i}").spawn.semantic_tags = [("class", f"obj{i}")]
        for j in range(cb.N_BASKET):
            getattr(self, f"basket{j}").spawn.semantic_tags = [("class", f"basket{j}")]
        self.robot_left.spawn.semantic_tags = [("class", "robot")]
        self.robot_right.spawn.semantic_tags = [("class", "robot")]
        if CAMS and HIDE_HOUSING:
            # Newton ray tracing ignores the near clipping plane: hide the housing the camera sits in
            self.robot_left.spawn.hide_camera_housing = True
            self.robot_right.spawn.hide_camera_housing = True


@configclass
class CoarsePolicyCfg(cb.CupBasketCriticCfg):
    """Teacher ``policy`` layout (163) with the coarse overhead-camera poses."""

    cube = ObsTerm(func=coarse_scene)
    relative = ObsTerm(func=coarse_relative)


@configclass
class WristObservationsCfg(cb.CupBasketObservationsCfg):
    coarse: CoarsePolicyCfg = CoarsePolicyCfg()


def mount_offset_tf(device):
    """(t (3,), quat wxyz (4,)) of the fixed mount change in the nominal camera (ROS) frame, or None."""
    if not any(MOUNT_OFF):
        return None
    from isaaclab.utils.math import quat_from_euler_xyz
    t = torch.tensor(MOUNT_OFF[:3], device=device)
    r = torch.tensor([math.radians(v) for v in MOUNT_OFF[3:]], device=device)
    return t, quat_from_euler_xyz(r[0:1], r[1:2], r[2:3])[0]


class _MountWithOffset(mdp.randomize_wrist_camera_mount):
    """randomize_wrist_camera_mount whose nominal mount carries the fixed WX_MOUNT_OFF change."""

    def __call__(self, env, env_ids, sensor_cfg, asset_cfg, position_range, rotation_range):
        if self.nominal_position is None:
            from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms
            camera, robot = env.scene.sensors[sensor_cfg.name], env.scene[asset_cfg.name]
            env.sim.forward()
            cp = robot.data.body_pos_w.torch[:, asset_cfg.body_ids[0]]
            cq = robot.data.body_quat_w.torch[:, asset_cfg.body_ids[0]]
            pos, quat = camera.data.pos_w, camera.data.quat_w_ros
            pos = pos.torch if hasattr(pos, "torch") else pos
            quat = quat.torch if hasattr(quat, "torch") else quat
            npos, nq = subtract_frame_transforms(cp, cq, pos, quat)
            off = mount_offset_tf(env.device)
            if off is not None:
                t, q = off
                npos, nq = combine_frame_transforms(npos, nq, t.expand_as(npos), q.expand_as(nq))
                print(f"WX_MOUNT_OFF {sensor_cfg.name}: {MOUNT_OFF} known={MOUNT_OFF_KNOWN}", flush=True)
            self.nominal_position, self.nominal_orientation = npos, nq
        super().__call__(env, env_ids, sensor_cfg, asset_cfg, position_range, rotation_range)


def _mount(arm: str, cam: str) -> EventTerm:
    return EventTerm(func=_MountWithOffset, mode="reset",
                     params={"sensor_cfg": SceneEntityCfg(cam), "asset_cfg": SceneEntityCfg(arm, body_names=["gripper"]),
                             "position_range": MOUNT_POS, "rotation_range": MOUNT_ROT})


def _phys_events() -> dict:
    from isaaclab.envs import mdp as imdp

    ev = {}
    parts = os.environ.get("WX_PHYS_PARTS", "gains,joints,mass,mat").split(",")
    arm_j = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    for arm in cb.ARMS:
        ev[f"{arm}_gains"] = EventTerm(func=imdp.randomize_actuator_gains, mode="reset", params={
            "asset_cfg": SceneEntityCfg(arm, joint_names=arm_j), "stiffness_distribution_params": (0.7, 1.3),
            "damping_distribution_params": (0.7, 1.3), "operation": "scale", "distribution": "uniform"})
        ev[f"{arm}_grip_gains"] = EventTerm(func=imdp.randomize_actuator_gains, mode="reset", params={
            "asset_cfg": SceneEntityCfg(arm, joint_names=["gripper"]), "stiffness_distribution_params": (0.7, 1.3),
            "damping_distribution_params": (0.7, 1.3), "operation": "scale", "distribution": "uniform"})
        ev[f"{arm}_joints"] = EventTerm(func=imdp.randomize_joint_parameters, mode="reset", params={
            "asset_cfg": SceneEntityCfg(arm, joint_names=arm_j + ["gripper"]), "friction_distribution_params": tuple(float(v) for v in os.environ.get("WX_PHYS_JF", "0.6,2.0").split(",")),
            "armature_distribution_params": (0.8, 1.3), "operation": "scale", "distribution": "uniform"})
    for i in range(cb.N_OBJ):
        ev[f"obj{i}_mass"] = EventTerm(func=imdp.randomize_rigid_body_mass, mode="reset", params={
            "asset_cfg": SceneEntityCfg(f"obj{i}"), "mass_distribution_params": (0.7, 1.3), "operation": "scale"})
        ev[f"obj{i}_mat"] = EventTerm(func=imdp.randomize_rigid_body_material, mode="reset", params={
            "asset_cfg": SceneEntityCfg(f"obj{i}"), "static_friction_range": (0.3, 0.9), "dynamic_friction_range": (0.3, 0.9),
            "restitution_range": (0.0, 0.02), "num_buckets": 64})
    keep = {"gains": ("_gains", "_grip_gains"), "joints": ("_joints",), "mass": ("_mass",), "mat": ("_mat",)}
    return {k: v for k, v in ev.items() if any(k.endswith(suf) for p in parts for suf in keep.get(p, ()))
            and not (k.endswith("_grip_gains") and "gains" not in parts)}


def _vis_events() -> dict:
    from isaaclab.envs import mdp as imdp

    ev = {"desk_color": EventTerm(func=imdp.randomize_visual_material, mode="reset", params={
        "materials": SceneEntityCfg("desk_visual"), "channels": {"color": {"choices": [list(c) for c in DESK_COLORS]}}})}
    if CLUTTER:
        ev["clutter_pose"] = EventTerm(func=clutter_reset, mode="reset")
        ev["floor_color"] = EventTerm(func=imdp.randomize_visual_material, mode="reset", params={
            "materials": SceneEntityCfg("room_floor_visual"), "channels": {"color": ((0.05, 0.05, 0.05), (0.75, 0.7, 0.65))}})
    if CLUTTER and not CLUTTER_REAL:
        ev["clutter_color_rgb"] = EventTerm(func=imdp.randomize_visual_material, mode="reset", params={
            "materials": [SceneEntityCfg(f"clutter{i}_visual") for i in range(0, CLUTTER, 2)],
            "channels": {"color": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))}})
    if CLUTTER > 1 and not CLUTTER_REAL:
        ev["clutter_color_pal"] = EventTerm(func=imdp.randomize_visual_material, mode="reset", params={
            "materials": [SceneEntityCfg(f"clutter{i}_visual") for i in range(1, CLUTTER, 2)],
            "channels": {"color": {"choices": [list(c) for c in CLUTTER_PAL]}}})
    if ARM_RAND:
        ev["arm_color"] = EventTerm(func=arm_color_reset, mode="reset")
    if _bg.ON:
        ev["bg_panels"] = EventTerm(func=_bg.bg_reset, mode="reset", params={"room_z": ROOM_Z})
    if cb.PALETTE == "random":
        ev["palette"] = EventTerm(func=palette_reset, mode="reset")
    elif cb.PALETTE == "paint9":
        ev["paint9"] = EventTerm(func=paint9_reset, mode="reset")
    elif PAINT and os.environ.get("WX_PALREG") == "1":  # a colour-registered segmenter on the fixed paints
        ev["palreg"] = EventTerm(func=palette_register_paint, mode="reset")
    elif PAINT:  # each paint colour s redrawn as s ** gamma, gamma in 1.0 .. 2.2 (uncalibrated paint / light / camera
        # response). One gamma for all three channels keeps the hue; drawing the channels independently turned the
        # violet basket blue now and then (as blue as the sky-blue cups). Finer variation: the image-space hue / cast aug.
        for name, srgb in [(f"obj{i}", cb.OBJ_SRGB[i]) for i in range(cb.N_OBJ)] + \
                          [(f"basket{j}", cb.BASKET_SRGB[j]) for j in range(cb.N_BASKET)]:
            ev[f"{name}_color"] = EventTerm(func=imdp.randomize_visual_material, mode="reset", params={
                "materials": SceneEntityCfg(f"{name}_visual"),
                "channels": {"color": {"choices": [[c ** gm for c in srgb] for gm in (1.0, 1.3, 1.6, 1.9, 2.2)]}}})
    return ev


@configclass
class WristEventsCfg(cb.CupBasketEventsCfg):
    coarse = EventTerm(func=coarse_reset, mode="reset")
    if R.on("PHYS"):
        locals().update(_phys_events())
    if R.on("VIS"):
        locals().update(_vis_events())
    if CAMS and (MOUNT_POS > 0 or MOUNT_ROT > 0 or any(MOUNT_OFF)):
        mount_left = _mount("robot_left", "wrist_left")
        mount_right = _mount("robot_right", "wrist_right")


@configclass
class WristEnvCfg(cb.CupBasketEnvCfg):
    scene: WristSceneCfg = WristSceneCfg(num_envs=512, env_spacing=ENV_SPACING, replicate_physics=True)
    observations: WristObservationsCfg = WristObservationsCfg()
    events: WristEventsCfg = WristEventsCfg()


def _render_cfg():
    from .render import with_camera

    return with_camera(WristEnvCfg)


def __getattr__(name: str):
    if name == "WristRenderEnvCfg":
        cfg = _render_cfg()
        globals()[name] = cfg
        return cfg
    raise AttributeError(name)
