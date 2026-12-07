"""VLA demonstration recorder (user 11/20: openpi / pi0.5 data with colours, baskets, stacking, failure recovery).

``isaaclab play ... --external_callback isaaclab_tutorial.tasks.bimanual.vla_record.install_vla_record`` (wx_run.sh
mode ``vlarec``). The scripted oracle V2 (``BITIDY_SCRIPT``, default ``oracle_cup_basket_v2:CupBasketScriptV2``, with
``BITIDY_CB_RETRIES`` retries) does the task on privileged state; every control step (30 Hz) of every env is recorded:

  images  top (D435, 320 x 180) and both wrist cameras (OV9732 lens remap, 224 x 168), JPEG on the GPU
  state   12 joint positions (left 6 = 5 arm + gripper, then right 6), rad
  action  12 absolute joint targets the oracle commands (goal = present + 0.033 * a for the arm joints, gripper open /
          closed target), and the raw 12-D env action
  task    an English instruction from the episode's command: colours, target basket, stacking ("on top of the aqua bowl")

Failure recovery (``WX_VLA_P_FAIL``, default 0.4 of the episodes): once per episode a perturbation hits one working arm:
  drop  gripper forced open for 8-16 steps while carrying / lowering -> the vessel falls, the oracle lets go and retries
  miss  arm joints pushed off (noise 0.5) for 10-20 steps on the way down to the rim -> the grasp misses / slips, retry
  bump  arm joints pushed off for 8-14 steps at a random moment (lift / carry) -> the oracle corrects
The EXECUTED action is perturbed, the RECORDED action stays the oracle's (what to do from the state the images show),
and ``perturbed`` marks those steps (dropped from training by default in the converter).

Only successful episodes are written: ``WX_VLA_DIR/ep_<tag>_<k>.npz`` (jpeg_top / jpeg_wl / jpeg_wr object arrays,
state, action, action_env, perturbed, phase, task, meta json). ``WX_VLA_EPISODES`` per process, then exit. The first
``WX_VLA_SAMPLES`` episodes (and the first recovery ones) also go to ``WX_VLA_SAMPLE_DIR`` as side-by-side mp4 clips.
"""

from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

NAMES = {  # paint name -> spoken variants
    "red": ("red",), "yellow": ("yellow",), "skyblue": ("sky blue", "light blue"), "pink": ("pink",),
    "aqua": ("aqua", "mint"), "royal": ("royal blue", "dark blue", "navy"), "white": ("white",),
    "violet": ("violet", "purple"), "jade": ("jade green", "green", "lime green"), "silver": ("silver", "grey"),
}
# --- nvcomp realpal (12/6): WX_VLA_NAMES="paint:name/name,..." spoken variants ("_" = space)
if os.environ.get("WX_VLA_NAMES"):
    for _kv in os.environ["WX_VLA_NAMES"].split(","):
        _k, _v = _kv.split(":")
        NAMES[_k] = tuple(_x.replace("_", " ") for _x in _v.split("/"))
TPL_PUT = ("put the {o} in the {b} basket", "place the {o} into the {b} basket", "move the {o} to the {b} basket",
           "pick up the {o} and put it in the {b} basket", "the {o} goes into the {b} basket")
TPL_STACK = ("put the {o} in the {b} basket on top of the {t}", "stack the {o} on the {t} in the {b} basket",
             "place the {o} onto the {t} in the {b} basket", "put the {o} in the {b} basket, stacked on the {t}")
# BITIDY_CB_RACK (11/22): cups go into the self-stacking cup rack
TPL_RACK = ("put the {o} in the cup rack", "drop the {o} into the cup rack", "place the {o} in the cup rack",
            "the {o} goes into the cup rack", "put the {o} into the cup holder")


def _f(name, d):
    return float(os.environ.get(name, d))


def _palette_names():
    from . import cup_basket_env_cfg as T

    if T.PALETTE == "paint9":
        return list(T.PAINT9_OBJ), list(T.PAINT9_BASKET)
    if T.PALETTE == "paint":
        return ["red", "yellow", "skyblue"] * 2, ["white", "violet", "silver"]
    return ["red", "green", "skyblue"] * 2, ["white", "silver", "silver"]


def instruction(cmd, loc, level, rng: random.Random, canonical: bool = False) -> tuple[str, list]:
    """cmd (2, 3) [object, basket, active] per arm slot; loc / level (6,) per object at reset."""
    from . import cup_basket_env_cfg as T

    on, bn = _palette_names()
    typ = ("cup", "bowl")

    chosen: dict = {}

    def nm(paint):  # one spoken name per colour within an instruction
        v = NAMES.get(paint, (paint,))
        if paint not in chosen:
            chosen[paint] = v[0] if canonical else rng.choice(v)
        return chosen[paint]

    parts, pairs = [], []
    for s in range(2):
        k, j, act = (int(v) for v in cmd[s])
        if not act:
            continue
        t = T.OBJ_TYPE[k]
        rack = getattr(T, "RACK", False) and t == T.CUP
        zone = T.RACK_LOC if rack else j
        same = [i for i in range(T.N_OBJ) if i != k and int(loc[i]) == zone and T.OBJ_TYPE[i] == t]
        top = max(same, key=lambda i: int(level[i])) if same else None
        o, b = f"{nm(on[k])} {typ[t]}", nm(bn[j])
        if rack:
            parts.append((TPL_RACK[0] if canonical else rng.choice(TPL_RACK)).format(o=o))
            pairs.append({"object": k, "basket": -1, "rack": True, "stack_on": top, "depth": len(same)})
            continue
        if top is None:
            parts.append((TPL_PUT[0] if canonical else rng.choice(TPL_PUT)).format(o=o, b=b))
        else:
            tt = f"{nm(on[top])} {typ[T.OBJ_TYPE[top]]}"
            parts.append((TPL_STACK[0] if canonical else rng.choice(TPL_STACK)).format(o=o, b=b, t=tt))
        pairs.append({"object": k, "basket": j, "stack_on": top, "depth": len(same)})
    if len(parts) == 2 and not canonical and rng.random() < 0.5:
        txt = f"{parts[0]}, and {parts[1].replace('put the ', 'the ', 1) if rng.random() < 0.3 else parts[1]}"
    else:
        txt = ". ".join(p[0].upper() + p[1:] for p in parts)
    return txt[0].upper() + txt[1:] + ".", pairs


TOP_WH, WR_WH = (320, 180), (224, 168)
# nvcomp-hires (12/1): V4_TOPHI=<H>x<W> -> the top image is the workspace window V4_TOP_CROP (x0,x1 of the frame width,
# full height) of the native render at H x W; obs_images also leaves the old whole-frame 320 x 180 image in st["top_lo"]
TOP_LO_WH = TOP_WH
_HI = os.environ.get("V4_TOPHI", "")
if _HI:
    TOP_WH = tuple(int(v) for v in _HI.split("x"))[::-1]
TOP_CROP = tuple(float(v) for v in os.environ.get("V4_TOP_CROP", "0.185,0.828").split(","))


def obs_images(env, st: dict, aug: bool):
    """The policy images of every env, uint8, before JPEG: top (n, 3, 180, 320) D435 view resized, wrists
    (n, 2, 3, 168, 224) through the OV9732 lens grid (one random lens per camera, drawn once into ``st["lens"]``), with
    the per-episode appearance aug ``st["taug"]`` / ``st["waug"]`` (TopAug) when ``aug``. Shared by the recorder and
    the closed-loop eval (vla_eval.py)."""
    from . import wx_real as R

    n, dev = env.num_envs, env.device
    top = env.scene.sensors["top_cam"].data.output["rgb"]
    top = (top.torch if hasattr(top, "torch") else top)[..., :3].permute(0, 3, 1, 2).float()
    if _HI:
        st["top_lo"] = F.interpolate(top, size=(TOP_LO_WH[1], TOP_LO_WH[0]), mode="bilinear", antialias=True,
                                     align_corners=False).round().clamp(0, 255).to(torch.uint8)
        wn_ = top.shape[-1]
        top = top[..., int(round(TOP_CROP[0] * wn_)):int(round(TOP_CROP[1] * wn_))]
    top = F.interpolate(top, size=(TOP_WH[1], TOP_WH[0]), mode="bilinear", antialias=True, align_corners=False)
    wr = []
    for name in ("wrist_left", "wrist_right"):
        x = env.scene.sensors[name].data.output["rgb"]
        wr.append((x.torch if hasattr(x, "torch") else x)[..., :3].permute(0, 3, 1, 2).float())
    x = torch.stack(wr, 1).reshape(2 * n, *wr[0].shape[1:])
    if "lens" not in st:  # one random lens per camera for the whole run (a physical camera does not change)
        dfov = R._u((2 * n,), R.WRIST_DFOV - R.WRIST_DFOV_J, R.WRIST_DFOV + R.WRIST_DFOV_J, dev)
        st["lens"] = R.wrist_grid(2 * n, dev, dfov, R._u((2 * n,), -0.08, 0.0, dev), R._u((2 * n, 2), -2.0, 2.0, dev),
                                  out_wh=WR_WH)
    if R.WRIST_POOL > 1:
        x = F.avg_pool2d(x, R.WRIST_POOL, R.WRIST_POOL)
    x = F.grid_sample(x, st["lens"], mode="bilinear", padding_mode="border", align_corners=False)
    if aug:  # venue / camera appearance per episode (colour temperature, exposure, gradient, shadows, noise, blur)
        top = st["taug"]((top / 255).permute(0, 2, 3, 1)).permute(0, 3, 1, 2) * 255
        x = st["waug"]((x / 255).permute(0, 2, 3, 1)).permute(0, 3, 1, 2) * 255
    to8 = lambda t: t.round().clamp(0, 255).to(torch.uint8)  # noqa: E731
    return to8(top), to8(x).reshape(n, 2, 3, WR_WH[1], WR_WH[0])


def install_vla_record() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from torchvision.io import encode_jpeg

    from . import cup_basket_env_cfg as T
    from . import env_cfg as base
    from . import wx_real as R
    from . import wx_student
    from .oracle_cup_basket_v2 import CARRY, DOWN, HOVER_P, LIFT, LOWER

    wx_student.register()
    inner_step = RslRlVecEnvWrapper.step
    out = os.path.expanduser(os.environ.get("WX_VLA_DIR", "~/wx/vla"))
    sdir = os.path.expanduser(os.environ.get("WX_VLA_SAMPLE_DIR", os.path.join(out, "samples")))
    os.makedirs(out, exist_ok=True)
    os.makedirs(sdir, exist_ok=True)
    tag = os.environ.get("WX_VLA_TAG", "0")
    target = int(_f("WX_VLA_EPISODES", 200))
    n_samples = int(_f("WX_VLA_SAMPLES", 3))
    p_fail = _f("WX_VLA_P_FAIL", 0.4)
    # WX_VLA_ABSTAIN=1 (11/21): "out of reach -> do not grasp" demos. Run with BITIDY_CB_UNREACH=0.40 (the commanded
    # vessels start out of reach of both arms) and a short episode (BITIDY_CB_EPISODE_S=3): the arms hold still with the
    # grippers open for the whole episode, which is saved when the env really placed the vessels out of reach
    # (meta failure = "abstain"). No oracle, no failure injection.
    ABSTAIN = os.environ.get("WX_VLA_ABSTAIN", "0") == "1"
    if ABSTAIN:
        p_fail = 0.0
    q = int(_f("WX_VLA_JPEG_Q", 88))
    AUG = os.environ.get("WX_VLA_AUG", "1") == "1"
    rng = random.Random(int(os.environ.get("SEED", "0")) * 1009 + 17)
    st: dict = {"k": 0, "saved": 0, "failed": 0, "rec_saved": 0, "samples": 0, "rec_samples": 0, "mode_ok": {}, "mode_n": {}}

    def jidx(env, arm):
        names = list(base.JOINTS)
        ids, _ = env.scene[arm].find_joints(names, preserve_order=True)
        return ids

    def frames(env):
        top, x = obs_images(env, st, AUG)
        jt = encode_jpeg(list(top), quality=q)
        jl = encode_jpeg(list(x[:, 0]), quality=q)
        jr = encode_jpeg(list(x[:, 1]), quality=q)
        return jt, jl, jr

    def new_episode(env, ids):
        if AUG:
            st["taug"].reset(ids)
            st["waug"].reset(torch.stack((2 * ids, 2 * ids + 1), -1).reshape(-1))
        cmd = T.command(env)
        s_ = T._state(env)
        for e in ids.tolist():
            txt, pairs = instruction(cmd[e].tolist(), s_["loc"][e].tolist(), s_["level"][e].tolist(), rng)
            canon, _ = instruction(cmd[e].tolist(), s_["loc"][e].tolist(), s_["level"][e].tolist(), rng, canonical=True)
            mode = rng.choice(("drop", "miss", "bump")) if rng.random() < p_fail else "none"
            act = [s for s in range(2) if int(cmd[e, s, 2])]
            st["ep"][e] = {"top": [], "wl": [], "wr": [], "state": [], "action": [], "action_env": [], "pert": [], "phase": [],
                           "task": txt, "task_canonical": canon, "pairs": pairs, "mode": mode,
                           "fail_arm": rng.choice(act) if act else 0, "fail_left": 0, "fail_at": None, "fired": False,
                           "abstain_ok": bool(s_["unreach_ok"][e]) if ABSTAIN and "unreach_ok" in s_ else False,
                           "slide_q": [round(float(v), 4) for v in s_["slide_q"][e]] if T.SLIDE else None}

    def step(self, actions):
        env = self.unwrapped
        n, dev = env.num_envs, env.device
        if "script" not in st:
            from .scripted import _script_class

            st["script"] = _script_class(os.environ.get("BITIDY_SCRIPT", "oracle_cup_basket_v2:CupBasketScriptV2"))(env)
            st["jl"], st["jr"] = jidx(env, "robot_left"), jidx(env, "robot_right")
            st["ep"] = {}
            if AUG:
                st["taug"] = R.TopAug(n, dev, jpeg_on=False, scale=float(os.environ.get("WX_VLA_AUG_TOP", "1.0")))
                st["waug"] = R.TopAug(2 * n, dev, motion_blur=True, jpeg_on=False,
                                      scale=float(os.environ.get("WX_VLA_AUG_WRIST", "0.8")))
            new_episode(env, torch.arange(n, device=dev))
            print(f"WX_VLA recording to {out}: {target} episodes, p_fail={p_fail}, example task: {st['ep'][0]['task']}", flush=True)
        script = st["script"]
        if ABSTAIN:  # hold still, grippers open
            a = torch.zeros((n, 12), device=dev)
            a[:, 5] = 1.0
            a[:, 11] = 1.0
        else:
            a = script.act()  # oracle action (12)
        ql = env.scene["robot_left"].data.joint_pos[:, st["jl"]]
        qr = env.scene["robot_right"].data.joint_pos[:, st["jr"]]
        state = torch.cat((ql, qr), -1)
        absa = state.clone()
        for o in (0, 6):
            absa[:, o:o + 5] = state[:, o:o + 5] + 0.033 * a[:, o:o + 5]
            absa[:, o + 5] = torch.where(a[:, o + 5] < 0, torch.full_like(a[:, o + 5], base.GRIPPER_CLOSED),
                                         torch.full_like(a[:, o + 5], base.PREGRASP_GRIPPER_POSITION))
        phases = torch.zeros((n, 2), dtype=torch.long, device=dev) if ABSTAIN else \
            torch.stack([arm.p for arm in script.arms], -1)
        # perturbation (failure injection)
        ex = a.clone()
        pert = torch.zeros(n, dtype=torch.bool, device=dev)
        ph = phases.tolist()
        for e, ep in st["ep"].items():
            if ep["mode"] == "none":
                continue
            s = ep["fail_arm"]
            o = 6 * s
            if ep["fail_left"] > 0:
                ep["fail_left"] -= 1
                pert[e] = True
                if ep["mode"] == "drop":
                    ex[e, o + 5] = 1.0
                else:
                    ex[e, o:o + 5] += 0.5 * torch.randn(5, device=dev)
                continue
            if ep["fired"]:
                continue
            p = ph[e][s]
            window = {"drop": (LIFT, LOWER), "miss": (HOVER_P, DOWN), "bump": (LIFT, CARRY)}[ep["mode"]]
            if window[0] <= p <= window[1] and rng.random() < (1 / 20 if ep["mode"] != "miss" else 1 / 6):
                ep["fired"] = True
                ep["fail_at"] = len(ep["state"])
                ep["fail_left"] = {"drop": rng.randint(8, 16), "miss": rng.randint(10, 20), "bump": rng.randint(8, 14)}[ep["mode"]]
        jt, jl, jr = frames(env)
        if st["k"] == int(_f("WX_VLA_PREVIEW_AT", 40)):
            preview(jt, jl, jr)
        s_cpu, a_cpu, ae_cpu = state.cpu().numpy(), absa.cpu().numpy(), a.cpu().numpy()
        p_cpu, ph_cpu = pert.cpu().numpy(), phases.cpu().numpy()
        if T.SLIDE:  # slide carriage position + target per arm (m), user 11/22
            sq = torch.cat((T._state(env)["slide_q"], T._state(env)["slide_target"]), -1).cpu().numpy()
        for e, ep in st["ep"].items():
            if T.SLIDE:
                ep.setdefault("slide", []).append(sq[e])
            ep["top"].append(jt[e].cpu().numpy().tobytes())
            ep["wl"].append(jl[e].cpu().numpy().tobytes())
            ep["wr"].append(jr[e].cpu().numpy().tobytes())
            ep["state"].append(s_cpu[e])
            ep["action"].append(a_cpu[e])
            ep["action_env"].append(ae_cpu[e])
            ep["pert"].append(bool(p_cpu[e]))
            ep["phase"].append(ph_cpu[e])
        result = inner_step(self, ex)
        dones = result[2].bool()
        ids = dones.nonzero().squeeze(-1)
        if len(ids):
            succ = env._bi_final[ids, -1].bool().tolist() if hasattr(env, "_bi_final") else [False] * len(ids)
            for e, ok in zip(ids.tolist(), succ):
                finish(st["ep"][e], bool(ok))
            script.reset(ids)
            new_episode(env, ids)
            if st["saved"] >= target:
                by = {m: "%d/%d" % (st["mode_ok"].get(m, 0), st["mode_n"].get(m, 0)) for m in st["mode_n"]}
                print(f"WX_VLA_DONE saved={st['saved']} recovery={st['rec_saved']} failed={st['failed']} by_mode={by}", flush=True)
                os._exit(0)
        st["k"] += 1
        return result

    def finish(ep, ok):
        if ABSTAIN:  # saved when the vessels were really out of reach and the episode ran to its (short) end
            ok = ep["abstain_ok"] and len(ep["state"]) >= 30
            ep["mode"], ep["fired"] = "abstain", True
        m = ep["mode"] if ep["fired"] else "none"
        st["mode_n"][m] = st["mode_n"].get(m, 0) + 1
        if not ok or len(ep["state"]) < 10:
            st["failed"] += 1
            # WX_VLA_FAIL_CLIPS=N (debug, 11/22): also clip the first N failed episodes (not saved as data)
            if st["failed"] <= int(os.environ.get("WX_VLA_FAIL_CLIPS", "0")) and len(ep["state"]) >= 10:
                clip(ep, os.path.join(sdir, f"fail_{tag}_{st['failed']:03d}_{m}.mp4"),
                     {"task": ep["task"], "failure": m, "fps": 30, "tag": tag})
            return
        st["mode_ok"][m] = st["mode_ok"].get(m, 0) + 1
        k = st["saved"]
        meta = {"task": ep["task"], "task_canonical": ep["task_canonical"], "pairs": ep["pairs"], "failure": m,
                "fail_at": ep["fail_at"], "fail_arm": ep["fail_arm"], "slide_q": ep.get("slide_q"), "fps": 30, "palette": os.environ.get("BITIDY_CB_PALETTE"),
                "seed": os.environ.get("SEED"), "tag": tag}
        np.savez(os.path.join(out, f"ep_{tag}_{k:05d}.npz"),
                 jpeg_top=np.array(ep["top"], dtype=object), jpeg_wl=np.array(ep["wl"], dtype=object),
                 jpeg_wr=np.array(ep["wr"], dtype=object), state=np.stack(ep["state"]).astype(np.float32),
                 action=np.stack(ep["action"]).astype(np.float32), action_env=np.stack(ep["action_env"]).astype(np.float32),
                 perturbed=np.array(ep["pert"]), phase=np.stack(ep["phase"]).astype(np.int8), meta=json.dumps(meta),
                 **({"slide": np.stack(ep["slide"]).astype(np.float32)} if ep.get("slide") else {}))
        st["saved"] += 1
        rec = m != "none"
        st["rec_saved"] += rec
        if (st["samples"] < n_samples and not rec) or (rec and st["rec_samples"] < max(1, n_samples // 2)):
            st["rec_samples" if rec else "samples"] += 1
            clip(ep, os.path.join(sdir, f"sample_{tag}_{k:05d}_{m}.mp4"), meta)
        if st["saved"] % 20 == 0:
            print(f"WX_VLA saved={st['saved']} recovery={st['rec_saved']} failed={st['failed']} steps={st['k']} "
                  f"last_len={len(ep['state'])} task={ep['task']!r}", flush=True)

    def preview(jt, jl, jr):
        """One image of every env at this step (top | left wrist | right wrist per row block): the per-episode variety
        (arm colours, photo walls / floor, lighting) at a glance."""
        import io

        from PIL import Image

        n = len(jt)
        cols = 2
        tw, th = TOP_WH[0] + 2 * WR_WH[0], max(TOP_WH[1], WR_WH[1])
        rows = (n + cols - 1) // cols
        im = Image.new("RGB", (cols * tw, rows * th))
        for e in range(n):
            r, c = divmod(e, cols)
            im.paste(Image.open(io.BytesIO(jt[e].cpu().numpy().tobytes())), (c * tw, r * th))
            im.paste(Image.open(io.BytesIO(jl[e].cpu().numpy().tobytes())), (c * tw + TOP_WH[0], r * th))
            im.paste(Image.open(io.BytesIO(jr[e].cpu().numpy().tobytes())), (c * tw + TOP_WH[0] + WR_WH[0], r * th))
        path = os.path.join(sdir, f"preview_{tag}.jpg")
        im.save(path, quality=90)
        print(f"WX_VLA sample preview {path}", flush=True)

    def clip(ep, path, meta):
        import io

        import imageio
        from PIL import Image, ImageDraw

        H = max(TOP_WH[1] + 30, WR_WH[1])
        W = TOP_WH[0] + 2 * WR_WH[0]
        txt = meta["task"] + (f"  [{meta['failure']} -> recovery]" if meta["failure"] != "none" else "")
        vw = imageio.get_writer(path, fps=30, codec="libx264", quality=7, macro_block_size=1)
        for i in range(len(ep["top"])):
            canvas = Image.new("RGB", (W, H))
            canvas.paste(Image.open(io.BytesIO(ep["top"][i])), (0, 0))
            canvas.paste(Image.open(io.BytesIO(ep["wl"][i])), (TOP_WH[0], 0))
            canvas.paste(Image.open(io.BytesIO(ep["wr"][i])), (TOP_WH[0] + WR_WH[0], 0))
            d = ImageDraw.Draw(canvas)
            d.text((4, TOP_WH[1] + 4), txt[:120], fill=(255, 255, 255))
            d.text((TOP_WH[0] + 4, WR_WH[1] + 4), f"t={i / 30:5.1f}s", fill=(200, 200, 200))
            if ep["pert"][i]:
                d.text((4, 4), "PERTURBED", fill=(255, 40, 40))
            vw.append_data(np.asarray(canvas))
        vw.close()
        print(f"WX_VLA sample clip {path}", flush=True)

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]
