"""Learned top-camera segmenter for the real deployment pipeline (replaces the colour thresholds of ``wx_top``).

Classes (per pixel): 0 table / background / distractor, 1 robot, 2-4 red / green / blue cup, 5-7 red / green / blue
bowl, 8-10 basket A (light grey) / B (wood) / C (dark grey). Per-instance classes (each vessel has a unique colour +
type) remove the cup / bowl clustering and the identity tracking of the threshold pipeline.

Network: a small U-Net (~0.6 M parameters) on the top image downscaled to 320 x 180 (the C920's 1280 x 720 / 4).

Data: ``install_segdata`` (callback) renders the overhead camera with ``instance_segmentation`` (raw ids + the
``idToLabels`` prim paths) while the privileged teacher works (plus random arm poses), and writes shards
``WX_SEG_DIR/seg_<rank>_<k>.npz`` (rgb 360 x 640 uint8, label uint8). ``python -m ...wx_seg train <dir> <out.pt>``
trains with the deployment image augmentation (``wx_real.TopAug``) applied on the fly.
"""

from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLS = 11
IN_H, IN_W = 180, 320


def _blk(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.GroupNorm(8, o), nn.ELU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.ELU())


# ---------------------------------------------------------------- colour-registered classes (user 11/20)
# With BITIDY_CB_PALETTE=random every episode paints every object in its own random colour. The segmenter then gets a
# registered palette (n, 9, 3) next to the image: entries 0-5 = the colours of vessels 0-5 (cups 0-2, bowls 3-5), 6-8 =
# baskets 0-2, image-space RGB in [0, 1]. Input = RGB + 9 maps exp(-|rgb - p_k|^2 / 2 sigma^2); the 11 output classes keep
# their meaning, but "the red cup" becomes "the vessel registered in the red slot". On the robot the palette comes from a
# colour dictionary (names -> RGB measured with the D435) and is refined online from the masks (PaletteRegistry).
N_PAL = 9
PAL_SIG = float(os.environ.get("WX_PAL_SIG", "0.12"))


def palette_maps(x: torch.Tensor, pal: torch.Tensor) -> torch.Tensor:
    """x (n, 3, h, w) in [0, 1], pal (n, 6, 3) -> (n, 6, h, w) colour-similarity maps."""
    d = (x.unsqueeze(1) - pal.view(pal.shape[0], N_PAL, 3, 1, 1).to(x.dtype)).pow(2).sum(2)
    return torch.exp(-d / (2 * PAL_SIG ** 2))


def jitter_palette(c: torch.Tensor, sat=(0.6, 1.3), hue_deg: float = 12.0) -> torch.Tensor:
    """c (..., 3) RGB: saturation scaled about the grey axis and hue rotated about it, per colour."""
    g = c.mean(-1, keepdim=True)
    s = torch.empty(c.shape[:-1] + (1,), device=c.device).uniform_(*sat)
    c = g + s * (c - g)
    th = torch.empty(c.shape[:-1] + (1,), device=c.device).uniform_(-hue_deg, hue_deg) * (3.14159265 / 180)
    a = 1 / 3 ** 0.5
    k = torch.full_like(c, a)
    c = c * torch.cos(th) + torch.cross(k, c, dim=-1) * torch.sin(th) + k * (k * c).sum(-1, keepdim=True) * (1 - torch.cos(th))
    return c.clamp(0, 1)


def palette_from_labels(x: torch.Tensor, y: torch.Tensor, gen=None) -> torch.Tensor:
    """Ground-truth palette for training: mean colour of each vessel pair / basket under its label (x (n, 3, h, w),
    y (n, h, w)); entries without pixels get a random colour."""
    n = x.shape[0]
    pal = torch.rand(n, N_PAL, 3, device=x.device)
    groups = [((2 + k),) for k in range(6)] + [((8 + j),) for j in range(3)]
    for e, cls in enumerate(groups):
        m = torch.zeros_like(y, dtype=torch.bool)
        for c in cls:
            m |= y == c
        cnt = m.flatten(1).sum(-1)
        mean = (x * m.unsqueeze(1)).flatten(2).sum(-1) / cnt.clamp(min=1).unsqueeze(-1)
        pal[:, e] = torch.where((cnt >= 12).unsqueeze(-1), mean, pal[:, e])
    return pal


class PaletteRegistry:
    """Per-env registered palette (n, 6, 3), image-space RGB. ``set`` at episode start (sim: the painted colours; robot:
    the colour dictionary), ``refine`` from each segmented top frame (EMA of the mean colour under the predicted masks)."""

    def __init__(self, n: int, dev):
        self.pal = torch.full((n, N_PAL, 3), 0.5, device=dev)

    def set(self, ids, pal: torch.Tensor) -> None:
        self.pal[ids] = pal.to(self.pal.device)

    @torch.no_grad()
    def refine(self, x: torch.Tensor, cls: torch.Tensor, rate: float = 0.2) -> None:
        """x (n, 3, h, w) [0, 1] the segmenter's input, cls (n, h, w) its classes."""
        meas = palette_from_labels(x, cls)
        groups = [((2 + k),) for k in range(6)] + [((8 + j),) for j in range(3)]
        for e, cl in enumerate(groups):
            m = torch.zeros_like(cls, dtype=torch.bool)
            for c in cl:
                m |= cls == c
            ok = (m.flatten(1).sum(-1) >= 30).unsqueeze(-1)
            self.pal[:, e] = torch.where(ok, (1 - rate) * self.pal[:, e] + rate * meas[:, e], self.pal[:, e])


def env_palette(env, create: bool = False):
    """The env's PaletteRegistry (BITIDY_CB_PALETTE=random), or None. ``create``: make an empty (grey) one if the
    episode's colours are not registered yet (perception can run before the first palette reset event)."""
    reg = getattr(env, "_wx_palreg", None)
    if reg is None and create:
        reg = env._wx_palreg = PaletteRegistry(env.num_envs, env.device)
    return reg


class SegNet(nn.Module):
    def __init__(self, ch=(24, 48, 96, 128), in_ch: int = 3):
        super().__init__()
        self.in_ch = in_ch
        self.pal = in_ch > 3
        self.e0, self.e1, self.e2, self.e3 = _blk(in_ch, ch[0]), _blk(ch[0], ch[1]), _blk(ch[1], ch[2]), _blk(ch[2], ch[3])
        self.d2, self.d1, self.d0 = _blk(ch[3] + ch[2], ch[2]), _blk(ch[2] + ch[1], ch[1]), _blk(ch[1] + ch[0], ch[0])
        self.out = nn.Conv2d(ch[0], N_CLS, 1)

    def forward(self, x):  # x (n, 3 [+ 6 palette maps], 180, 320) in [0, 1]
        x = torch.cat((x[:, :3] - 0.5, x[:, 3:]), 1) if x.shape[1] > 3 else x - 0.5
        e0 = self.e0(x)
        e1 = self.e1(F.max_pool2d(e0, 2))
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        d2 = self.d2(torch.cat((up(e3, e2), e2), 1))
        d1 = self.d1(torch.cat((up(d2, e1), e1), 1))
        d0 = self.d0(torch.cat((up(d1, e0), e0), 1))
        return self.out(d0)


def label_lut(id_to_labels: dict) -> dict:
    """Instance id -> class from the prim paths (``.../Obj<k>/...``, ``.../Basket<j>/...``, ``.../robot_*``)."""
    out = {}
    for k, v in id_to_labels.items():
        if isinstance(k, tuple):  # (id,) style keys
            k = k[0] if len(k) == 1 else k
        if isinstance(k, str) and k.strip("()").replace(",", "").strip().isdigit():
            k = int(k.strip("()").split(",")[0])
        if not isinstance(k, int):
            continue
        path = v if isinstance(v, str) else str(v)
        m = re.search(r"obj(\d)", path, re.I)
        if m:
            i = int(m.group(1))
            out[int(k)] = 2 + i  # objects 0-2 cups -> 2-4, 3-5 bowls -> 5-7 (same order)
            continue
        m = re.search(r"basket(\d)", path, re.I)
        if m:
            out[int(k)] = 8 + int(m.group(1))
            continue
        if "robot" in path.lower():
            out[int(k)] = 1
    return out


@torch.no_grad()
def segment(net: SegNet, rgb: torch.Tensor, logits_out: bool = False, palette=None, registry=None):
    """rgb (n, H, W, 3) float [0, 1] at any resolution -> class map (n, h, w) long at the net's input size (180 x 320
    for the top segmenter). ``logits_out``: also the logits (n, N_CLS, h, w) bf16 (sub-pixel lookups)."""
    hw = getattr(net, "in_hw", (IN_H, IN_W))
    x = rgb.permute(0, 3, 1, 2)
    if tuple(x.shape[-2:]) != tuple(hw):
        x = F.interpolate(x, size=hw, mode="area")
    if getattr(net, "pal", False):
        if palette is None:
            raise RuntimeError("palette-conditioned segmenter needs a palette (BITIDY_CB_PALETTE=random)")
        x3 = x
        x = torch.cat((x, palette_maps(x, palette)), 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(x)
    if registry is not None and getattr(net, "pal", False):
        registry.refine(x3.float(), logits.argmax(1))
    cls = logits.float().argmax(1) if not logits_out else logits.argmax(1)
    return (cls, logits) if logits_out else cls


def load(path: str, dev) -> SegNet:
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = SegNet(in_ch=int(ck.get("in_ch", 3))).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.in_hw = tuple(ck.get("in_hw", (IN_H, IN_W)))
    return net.eval()


# ---------------------------------------------------------------- data collection (callback)


def install_segdata() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from . import wx_student

    wx_student.register()
    inner_step = RslRlVecEnvWrapper.step
    out = os.path.expanduser(os.environ.get("WX_SEG_DIR", "~/wx/segdata"))
    os.makedirs(out, exist_ok=True)
    every, shards, per = int(os.environ.get("WX_SEG_EVERY", "12")), int(os.environ.get("WX_SEG_SHARDS", "8")), int(os.environ.get("WX_SEG_PER", "6"))
    tag = os.environ.get("WX_SEG_TAG", "0")
    st: dict = {"k": 0, "buf": [], "shard": 0}

    def step(self, actions):
        env = self.unwrapped
        if "script" not in st:
            from .scripted import _script_class

            st["script"] = _script_class(os.environ.get("BITIDY_SCRIPT", "residual:ResidualScript"))(env)
        a = st["script"].act()
        # some arms wander (random targets) for poses the teacher never shows
        if os.environ.get("WX_SEG_RANDOM", "1") == "1":
            wander = (torch.arange(env.num_envs, device=env.device) % 4 == 0).unsqueeze(-1)
            a = torch.where(wander, a + 0.6 * torch.randn_like(a), a)
        result = inner_step(self, a)
        dones = result[2].bool()
        ids = dones.nonzero().squeeze(-1)
        if len(ids):
            st["script"].reset(ids)
        st["k"] += 1
        if st["k"] % every == 0 and st["k"] > 3:
            cam = env.scene.sensors["top_cam"]
            if "lut" not in st:
                info = cam.data.info
                seginfo = info["semantic_segmentation"] if isinstance(info, dict) else info[0]["semantic_segmentation"]
                id2 = seginfo.get("idToLabels", seginfo.get("idToSemantics", seginfo)) if isinstance(seginfo, dict) else seginfo
                lut = label_lut(id2)
                print(f"WX_SEG raw keys sample={list(id2.items())[:4]}", flush=True)
                mx = max(list(lut.keys()) + [0]) + 1
                t = torch.zeros(mx + 1, dtype=torch.uint8, device=env.device)
                for k, v in lut.items():
                    t[k] = v
                st["lut"] = t
                print(f"WX_SEG ids={len(id2)} mapped={len(lut)} classes={sorted(set(lut.values()))} sample={list(id2.items())[:3]}", flush=True)
            rgb = cam.data.output["rgb"]
            rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3]
            seg = cam.data.output["semantic_segmentation"]
            seg = (seg.torch if hasattr(seg, "torch") else seg)[..., 0].long().clamp(0, len(st["lut"]) - 1)
            lab = st["lut"][seg]
            st["buf"].append((rgb.to(torch.uint8).cpu().numpy(), lab.cpu().numpy()))
            if len(st["buf"]) >= per:
                rgbs = np.concatenate([b[0] for b in st["buf"]])
                labs = np.concatenate([b[1] for b in st["buf"]])
                np.savez(os.path.join(out, f"seg_{tag}_{st['shard']:03d}.npz"), rgb=rgbs, label=labs)
                print(f"WX_SEG shard {st['shard']} {rgbs.shape} class_frac={np.bincount(labs.reshape(-1)[::97], minlength=N_CLS) / (labs.size / 97)}", flush=True)
                st["buf"] = []
                st["shard"] += 1
                if st["shard"] >= shards:
                    os._exit(0)
        return result

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]


def install_wsegdata() -> list[str]:
    """Wrist-segmenter data (``WX_WSEG_COLLECT=1``, set by ``wx_run.sh wsegdata``): both wrist cameras' 320 x 240 renders
    remapped through a random OV9732 lens (diagonal FOV 100 +- 4 deg, barrel k1, principal point; labels nearest) while
    the privileged teacher works (a quarter of the envs with random action noise). Shards
    ``WX_SEG_DIR/wseg_<tag>_<k>.npz`` (rgb (m, 240, 320, 3) uint8, label (m, 240, 320) uint8); frames whose wrist view
    contains no vessel are subsampled (``WX_WSEG_EMPTY_P``)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from . import wx_real as R
    from . import wx_student

    wx_student.register()
    inner_step = RslRlVecEnvWrapper.step
    out = os.path.expanduser(os.environ.get("WX_SEG_DIR", "~/wx/wsegdata"))
    os.makedirs(out, exist_ok=True)
    every, shards = int(os.environ.get("WX_SEG_EVERY", "15")), int(os.environ.get("WX_SEG_SHARDS", "24"))
    tag = os.environ.get("WX_SEG_TAG", "0")
    empty_p = float(os.environ.get("WX_WSEG_EMPTY_P", "0.25"))
    st: dict = {"k": 0, "shard": 0}

    def step(self, actions):
        env = self.unwrapped
        n, dev = env.num_envs, env.device
        if "script" not in st:
            from .scripted import _script_class

            st["script"] = _script_class(os.environ.get("BITIDY_SCRIPT", "residual:ResidualScript"))(env)
        a = st["script"].act()
        if os.environ.get("WX_SEG_RANDOM", "1") == "1":
            wander = (torch.arange(n, device=dev) % 4 == 0).unsqueeze(-1)
            a = torch.where(wander, a + 0.6 * torch.randn_like(a), a)
        result = inner_step(self, a)
        ids = result[2].bool().nonzero().squeeze(-1)
        if len(ids):
            st["script"].reset(ids)
        st["k"] += 1
        if st["k"] % every == 0 and st["k"] > 3:
            rgbs, labs = [], []
            for name in ("wrist_left", "wrist_right"):
                cam = env.scene.sensors[name]
                if name not in st:
                    info = cam.data.info
                    seginfo = info["semantic_segmentation"] if isinstance(info, dict) else info[0]["semantic_segmentation"]
                    id2 = seginfo.get("idToLabels", seginfo.get("idToSemantics", seginfo)) if isinstance(seginfo, dict) else seginfo
                    lut = label_lut(id2)
                    t = torch.zeros(max(list(lut.keys()) + [0]) + 2, dtype=torch.uint8, device=dev)
                    for k, v in lut.items():
                        t[k] = v
                    st[name] = t
                    print(f"WX_WSEG {name} ids={len(id2)} mapped={len(lut)} classes={sorted(set(lut.values()))}", flush=True)
                rgb = cam.data.output["rgb"]
                rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3]
                seg = cam.data.output["semantic_segmentation"]
                seg = (seg.torch if hasattr(seg, "torch") else seg)[..., 0].long().clamp(0, len(st[name]) - 1)
                rgbs.append(rgb.to(torch.uint8))
                labs.append(st[name][seg])
            rgb = torch.stack(rgbs, 1).reshape(2 * n, *rgbs[0].shape[1:])  # (2n, 240, 320, 3)
            lab = torch.stack(labs, 1).reshape(2 * n, *labs[0].shape[1:])
            dfov = R._u((2 * n,), R.WRIST_DFOV - R.WRIST_DFOV_J, R.WRIST_DFOV + R.WRIST_DFOV_J, dev)
            k1 = R._u((2 * n,), -0.08, 0.0, dev)
            pp = R._u((2 * n, 2), -2.0, 2.0, dev)
            g = R.wrist_grid(2 * n, dev, dfov, k1, pp, out_wh=(R.WRIST_SRC_W, R.WRIST_SRC_H))
            x = rgb.permute(0, 3, 1, 2).float()
            if R.WRIST_POOL > 1:
                x = F.avg_pool2d(x, R.WRIST_POOL, R.WRIST_POOL)
            x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
            y = F.grid_sample(lab[:, None].float(), g, mode="nearest", padding_mode="border", align_corners=False)[:, 0]
            has = ((y >= 2) & (y <= 7)).flatten(1).any(-1)
            keep = has | (torch.rand(2 * n, device=dev) < empty_p)
            x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)[keep].cpu().numpy()
            y = y.to(torch.uint8)[keep].cpu().numpy()
            np.savez(os.path.join(out, f"wseg_{tag}_{st['shard']:03d}.npz"), rgb=x, label=y)
            print(f"WX_WSEG shard {st['shard']} {x.shape} with_vessel={float(has.float().mean()):.2f} "
                  f"class_frac={np.round(np.bincount(y.reshape(-1)[::97], minlength=N_CLS) / (y.size / 97), 4).tolist()}", flush=True)
            st["shard"] += 1
            if st["shard"] >= shards:
                os._exit(0)
        return result

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]


# ---------------------------------------------------------------- training


def train(data_dir: str, out: str, epochs: int = 12, batch: int = 48, lr: float = 2e-3) -> None:
    """Top segmenter (default) or, with ``WX_SEG_IN=120x160 WX_SEG_GLOB=wseg_*.npz WX_SEG_MBLUR=1``, the wrist segmenter."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from wx_real import TopAug  # noqa: E402  (standalone: no Isaac Lab import)

    IN_H, IN_W = (int(v) for v in os.environ.get("WX_SEG_IN", f"{globals()['IN_H']}x{globals()['IN_W']}").split("x"))
    dev = "cuda"
    files = sorted(glob.glob(os.path.join(data_dir, os.environ.get("WX_SEG_GLOB", "seg_*.npz"))))
    rgbs, labs = [], []
    for f in files:
        d = np.load(f)
        rgbs.append(torch.from_numpy(d["rgb"]))
        labs.append(torch.from_numpy(d["label"]))
    rgb = torch.cat(rgbs)  # (N, 360, 640, 3) uint8 (CPU)
    lab = torch.cat(labs)
    n = len(rgb)
    # labels at the network resolution (nearest)
    lab_s = F.interpolate(lab[:, None].float(), size=(IN_H, IN_W), mode="nearest")[:, 0].to(torch.uint8)
    perm = torch.randperm(n)
    val, tr = perm[: max(64, n // 20)], perm[max(64, n // 20):]
    freq = torch.bincount(lab_s[tr[:2000]].reshape(-1).long(), minlength=N_CLS).float()
    w = (freq.sum() / (freq + 1.0)).pow(0.5)
    w = (w / w.mean()).to(dev)
    print(f"SEG data n={n} files={len(files)} class_freq={(freq / freq.sum()).tolist()}", flush=True)
    use_pal = os.environ.get("WX_SEG_PAL") == "1"
    in_ch = 3 + (N_PAL if use_pal else 0)
    net = SegNet(in_ch=in_ch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    aug = TopAug(batch, dev, motion_blur=os.environ.get("WX_SEG_MBLUR") == "1")

    def prep(idx, augment):
        x = rgb[idx].to(dev, non_blocking=True).float() / 255.0
        x_ref = F.interpolate(x.permute(0, 3, 1, 2), size=(IN_H, IN_W), mode="area") if use_pal else None
        if augment:
            aug.reset(None)
            x = aug(x[: batch] if len(x) == batch else x, n=len(x))
        x = F.interpolate(x.permute(0, 3, 1, 2), size=(IN_H, IN_W), mode="area")
        y = lab_s[idx].to(dev).long()
        if use_pal:  # registered palette = the true mean colours, perturbed (registration under other light, EMA lag)
            # measured on the frame BEFORE the venue / exposure augmentation (11/20 05:30): the registration is taken once,
            # the camera's exposure (x0.5-1.8), colour cast and hue then move; the net must still match it
            pal = palette_from_labels(x_ref, y)
            # (gamma 0.7-1.4: the sim's initial registration is the paint value, not the rendered colour)
            # + saturation 0.6-1.3x and hue +-12 deg (paint batches, washed-out light, a dictionary measured elsewhere)
            pal = jitter_palette(pal.clamp(1e-3, 1), sat=(0.6, 1.3), hue_deg=12.0)
            g_ = torch.empty(pal.shape[0], N_PAL, 1, device=dev).uniform_(0.7, 1.4)
            pal = pal.clamp(1e-3, 1).pow(g_) * torch.empty(pal.shape[0], N_PAL, 1, device=dev).uniform_(0.85, 1.15)
            pal = pal + 0.03 * torch.randn_like(pal)
            x = torch.cat((x, palette_maps(x, pal.clamp(0, 1))), 1)
        return x, y

    it = 0
    for ep in range(epochs):
        net.train()
        p = tr[torch.randperm(len(tr))]
        tot = 0.0
        for b in range(0, len(p) - batch + 1, batch):
            x, y = prep(p[b: b + batch], True)
            # random flips keep the geometry consistent with the label (both flipped)
            if torch.rand(()) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(net(x).float(), y, weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            it += 1
        net.eval()
        inter = torch.zeros(N_CLS, device=dev)
        union = torch.zeros(N_CLS, device=dev)
        with torch.no_grad():
            for b in range(0, len(val), batch):
                idx = val[b: b + batch]
                x, y = prep(idx, True)
                pr = net(x).argmax(1)
                for c in range(N_CLS):
                    inter[c] += ((pr == c) & (y == c)).sum()
                    union[c] += ((pr == c) | (y == c)).sum()
        iou = (inter / union.clamp(min=1)).tolist()
        print(f"SEG epoch {ep + 1}/{epochs} loss {tot / max(1, len(p) // batch):.4f} val_IoU(aug) {[round(v, 3) for v in iou]} mIoU {sum(iou) / N_CLS:.3f}", flush=True)
        torch.save({"state_dict": net.state_dict(), "iou": iou, "in_hw": (IN_H, IN_W), "in_ch": in_ch}, out)
    print(f"SEG_SAVED {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], epochs=int(sys.argv[4]) if len(sys.argv) > 4 else 12)
