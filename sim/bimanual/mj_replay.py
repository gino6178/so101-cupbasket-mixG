"""Replay MuJoCo episodes in Isaac for rendering only (user 11/22: plan + physics in MuJoCo, render in Isaac).

    .\\sim\\wx_run.ps1 vlareplay <tag> WX_REPLAY_DIR=E:/so101_sim_runs/mj_replay/basket WX_VLA_DIR=... [KEY=VAL ...]

Input: the npz episodes ``sim/mj/run.py --record DIR`` writes for successful episodes (30 Hz: ``L_q`` / ``R_q`` 5 arm
joints + gripper + slide, ``L_cmd`` / ``R_cmd`` the commanded targets, ``obj`` (T, 6, 7) pos + wxyz quat, ``baskets``
(3, 3) x y yaw, ``pairs``, ``rack``). Every control step each env's frame k is written into Isaac (joint state +
targets, slide carriage, vessel poses with zero velocity, basket poses), the env steps once (zero relative arm action:
the joints hold; physics only for that 1/30 s, overwritten next frame) and the cameras are recorded. When an episode's
frames run out it is saved in vla_record's npz format (jpeg_top / jpeg_wl / jpeg_wr, state, action = MuJoCo commanded
absolute joint targets, slide, meta) and the env is reset (new paint / light / clutter / background), then the next
file plays.

Frames: MuJoCo desk z = 0, pan axes on y = 0; Isaac TABLE_TOP 0.032 and (slide stages, mirrored right) pan axes on
y = 0.0222 -> Isaac = MuJoCo + (0, 0.0222, 0.032). Run with the cb3_geo.env geometry (bases -0.07 / 0.41, baskets
0.18 x 0.12), BITIDY_CB_SLIDE=1, all BASE_* offsets 0, BITIDY_CB_REPLAY=1, a long BITIDY_CB_EPISODE_S.
"""

import glob
import math
import json
import os
import random

import numpy as np
import torch

from .vla_record import TOP_WH, WR_WH, instruction, obs_images

OFF = np.array([0.0, float(os.environ.get("WX_REPLAY_DY", 0.0222)), 0.032])
CLR = float(os.environ.get("WX_REPLAY_CLUTTER_CLR", 0.12))  # m: table clutter kept this far from the swept area
# MuJoCo (sim2real so101_new_calib) -> Isaac SO-101 joint zero offsets, fitted over a replay (rms 0.2 mm): the MuJoCo
# elbow carries a ~5 deg calibration offset. q_isaac = q_mujoco + DQ (pan, lift, elbow, wrist_flex, wrist_roll).
DQ = {"L": np.radians([0.01, -0.01, 6.35, -0.29, -1.69]), "R": np.radians([0.02, -0.03, 6.46, 0.0, -3.41])}


def _f(n, d):
    return float(os.environ.get(n, d))


def install_mj_replay() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from torchvision.io import encode_jpeg

    from . import cup_basket_env_cfg as T
    from . import env_cfg as base
    from . import wx_real as R
    from . import wx_student

    wx_student.register()  # the Wrist task (cameras) lives there
    inner_step = RslRlVecEnvWrapper.step
    files = sorted(glob.glob(os.path.join(os.environ["WX_REPLAY_DIR"], "*.npz")))
    if not files:
        raise FileNotFoundError(f"no npz in WX_REPLAY_DIR={os.environ.get('WX_REPLAY_DIR')}")
    rng = random.Random(int(os.environ.get("SEED", "0")) * 7 + 3)
    rng.shuffle(files)
    out = os.path.expanduser(os.environ.get("WX_VLA_DIR", "~/wx/vla_replay"))
    os.makedirs(out, exist_ok=True)
    tag = os.environ.get("WX_VLA_TAG", "rp")
    target = int(_f("WX_VLA_EPISODES", len(files)))
    q = int(_f("WX_VLA_JPEG_Q", 88))
    AUG = os.environ.get("WX_VLA_AUG", "1") == "1"
    st: dict = {"next": 0, "saved": 0, "fk": []}

    def load(env, e):
        if st["next"] >= len(files):
            return None
        z = np.load(files[st["next"]], allow_pickle=True)
        st["next"] += 1
        ep = {k: z[k] for k in z.files}
        ep["file"] = os.path.basename(files[st["next"] - 1])
        ep["k"] = 0
        ep["T"] = len(ep["L_q"])
        # instruction from the recorded pairs (cmd slot = arm by side: the MuJoCo planner's rule)
        cmd = [[0, 0, 0], [0, 0, 0]]
        for o, j in ep["pairs"].tolist():
            x0 = ep["obj"][0, o, 0]
            s = 0 if x0 < 0.5 * (T.LEFT_BASE[0] + T.FACING_X) else 1
            cmd[s] = [int(o), int(j), 1]
        loc, level = [-1] * T.N_OBJ, [0] * T.N_OBJ
        ep["task"], ep["pairs_meta"] = instruction(cmd, loc, level, rng)
        ep["canon"], _ = instruction(cmd, loc, level, rng, canonical=True)
        ep["top"], ep["wl"], ep["wr"], ep["state"], ep["act"] = [], [], [], [], []
        dev = env.device
        # MuJoCo is the reference: the data keeps MuJoCo's joint values; only what Isaac DISPLAYS is converted
        disp = {s_: ep[s_ + "_q"].copy() for s_ in ("L", "R")}
        for s_ in ("L", "R"):
            disp[s_][:, :5] += DQ[s_]
        ep["tL"] = torch.tensor(disp["L"], dtype=torch.float32, device=dev)
        ep["tR"] = torch.tensor(disp["R"], dtype=torch.float32, device=dev)
        o = ep["obj"]
        tO = np.concatenate((o[..., :3] + OFF, o[..., 4:7], o[..., 3:4]), -1)  # wxyz -> xyzw, MuJoCo -> Isaac frame
        ep["tO"] = torch.tensor(tO, dtype=torch.float32, device=dev)
        bk = np.zeros((3, 7))
        for j, (x, y, yaw) in enumerate(ep["baskets"]):
            bk[j] = [x + OFF[0], y + OFF[1], T.TABLE_TOP, 0, 0, np.sin(yaw / 2), np.cos(yaw / 2)]
        ep["tB"] = torch.tensor(bk, dtype=torch.float32, device=dev)
        # per-episode slide stages (MuJoCo randomizes base back / side / jitter / yaw like the collection): MuJoCo
        # stage = pan axis at slide 0, Isaac stage_pose = arm root at slide 0 (root = pan + R(yaw)(-0.0232, -0.0222)
        # in the MuJoCo frame, then the frame offset OFF); Isaac root yaw = MuJoCo stage yaw + pi/2
        if "stages" in ep and np.asarray(ep["stages"]).shape == (2, 3):
            sp = np.zeros((2, 3))
            for a_, (x_, y_, yw) in enumerate(np.asarray(ep["stages"], dtype=float)):
                c_, s_y = math.cos(yw), math.sin(yw)
                sp[a_, 0] = x_ + c_ * -0.0232 - s_y * -0.0222 + OFF[0]
                sp[a_, 1] = y_ + s_y * -0.0232 + c_ * -0.0222 + OFF[1]
                sp[a_, 2] = math.atan2(math.sin(yw + math.pi / 2), math.cos(yw + math.pi / 2))
            ep["tS"] = torch.tensor(sp, dtype=torch.float32, device=dev)
        _clear_clutter(env, e, ep)
        ep["tGL"] = torch.tensor(ep["L_cmd"][:, 5], dtype=torch.float32, device=dev)
        ep["tGR"] = torch.tensor(ep["R_cmd"][:, 5], dtype=torch.float32, device=dev)
        return ep

    def _clear_clutter(env, e, ep):
        """User 11/22: Isaac's random clutter must never stand in the way. The swept area of this episode = every
        recorded gripper and vessel position (MuJoCo -> Isaac frame); table clutter closer than CLR to it is hidden
        under the floor for the episode (wx_env redraws clutter at the next reset)."""
        try:
            from . import wx_env as W
        except Exception:  # noqa: BLE001
            return
        n_cl = getattr(W, "CLUTTER", 0)
        if not n_cl:
            return
        pts = [ep["obj"][:, :, :2].reshape(-1, 2)]
        for s_ in ("L", "R"):
            if s_ + "_grip_pos" in ep:
                pts.append(ep[s_ + "_grip_pos"][:, :2])
        pts = np.concatenate(pts) + OFF[:2]
        pts = torch.tensor(pts[:: max(1, len(pts) // 4000)], dtype=torch.float32, device=env.device)
        org = env.scene.env_origins[e]
        hidden = 0
        for i in range(n_cl):
            obj = env.scene[f"clutter{i}"]
            p = obj.data.root_pos_w.torch[e] - org
            if p[2] < W.ROOM_Z + 0.3:  # on the floor / already hidden: not on the table
                continue
            if float(torch.linalg.vector_norm(pts - p[:2], dim=-1).min()) < CLR:
                pose = obj.data.root_pose_w.torch[e:e + 1].clone() if hasattr(obj.data, "root_pose_w") else None
                if pose is None:
                    continue
                pose[0, 2] = W.ROOM_Z - 2.0 + org[2]
                obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=torch.tensor([e], device=env.device))
                hidden += 1
        if hidden:
            print(f"WX_REPLAY clutter hidden in env {e}: {hidden} (in the way of the replayed motion)", flush=True)

    def write_frame(env):
        n, dev = env.num_envs, env.device
        if "jl" not in st:
            st["jl"] = env.scene["robot_left"].find_joints(list(base.JOINTS), preserve_order=True)[0]
            st["jr"] = env.scene["robot_right"].find_joints(list(base.JOINTS), preserve_order=True)[0]
        # gather frame k of every env from the per-episode tensors (preloaded on the GPU in load())
        kk = [min(st["ep"][e]["k"], st["ep"][e]["T"] - 1) for e in range(n)]
        ql = torch.stack([st["ep"][e]["tL"][kk[e]] for e in range(n)])
        qr = torch.stack([st["ep"][e]["tR"][kk[e]] for e in range(n)])
        obj = torch.stack([st["ep"][e]["tO"][kk[e]] for e in range(n)])
        bk = torch.stack([st["ep"][e]["tB"] for e in range(n)])
        ids = torch.arange(n, device=dev)
        org = env.scene.env_origins
        for name, qq, jj in (("robot_left", ql[:, :6], st["jl"]), ("robot_right", qr[:, :6], st["jr"])):
            rb = env.scene[name]
            rb.write_joint_state_to_sim_index(position=qq, velocity=torch.zeros_like(qq), joint_ids=jj, env_ids=ids)
            rb.set_joint_position_target_index(target=qq, joint_ids=jj, env_ids=ids)
        if T.SLIDE:
            s_ = T._state(env)
            if all("tS" in st["ep"][e] for e in range(n)):
                sp = torch.stack([st["ep"][e]["tS"] for e in range(n)])
                s_["stage_pose"][:] = sp
                for a_, name_ in enumerate(T.ARMS):
                    stage = torch.zeros((n, 7), device=dev)
                    stage[:, :2] = sp[:, a_, :2]
                    stage[:, 2] = T.SLIDE_DZ
                    stage[:, 5], stage[:, 6] = torch.sin(sp[:, a_, 2] / 2), torch.cos(sp[:, a_, 2] / 2)
                    stage[:, :3] += org
                    env.scene[f"slide_{name_}"].write_root_pose_to_sim_index(root_pose=stage, env_ids=ids)
            s_["slide_q"][:, 0], s_["slide_q"][:, 1] = ql[:, 6], qr[:, 6]
            s_["slide_target"][:] = s_["slide_q"]
            T._slide_write(env, ids)
        zero6 = torch.zeros((n, 6), device=dev)
        for i in range(T.N_OBJ):
            pose = obj[:, i].clone()
            pose[:, :3] += org
            env.scene[f"obj{i}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            env.scene[f"obj{i}"].write_root_velocity_to_sim_index(root_velocity=zero6, env_ids=ids)
        for j in range(3):
            pose = bk[:, j].clone()
            pose[:, :3] += org
            env.scene[f"basket{j}"].write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        gl = torch.stack([st["ep"][e]["tGL"][kk[e]] for e in range(n)])
        gr = torch.stack([st["ep"][e]["tGR"][kk[e]] for e in range(n)])
        a = torch.zeros((n, 12), device=dev)
        a[:, 5] = torch.where(gl < 0.1, -1.0, 1.0)  # binary gripper from the commanded gripper (closed -0.17, open 0.40)
        a[:, 11] = torch.where(gr < 0.1, -1.0, 1.0)
        return a

    def save(e):
        ep = st["ep"][e]
        k = st["saved"]
        meta = {"task": ep["task"], "task_canonical": ep["canon"], "pairs": ep["pairs_meta"], "failure": "none",
                "source": "mujoco_replay", "mj_file": ep["file"], "fps": 30, "tag": tag,
                "palette": os.environ.get("BITIDY_CB_PALETTE"), "slide_axis": "robot +x (left: env +y, right: env -y)",
                "joint_convention": "mujoco sim2real so101_new_calib (q_isaac = q_mujoco + DQ)",
                "dq_deg": {k: np.degrees(v).round(2).tolist() for k, v in DQ.items()}}
        act = np.stack(ep["act"]).astype(np.float32)
        np.savez(os.path.join(out, f"ep_{tag}_{k:05d}.npz"), jpeg_top=np.array(ep["top"], dtype=object),
                 jpeg_wl=np.array(ep["wl"], dtype=object), jpeg_wr=np.array(ep["wr"], dtype=object),
                 state=np.stack(ep["state"])[:, :12].astype(np.float32), state_slide=np.stack(ep["state"])[:, 12:].astype(np.float32),
                 action=act[:, :12], action_env=act[:, :12],
                 slide=act[:, 12:], perturbed=np.zeros(len(act), bool), phase=np.zeros((len(act), 2), np.int8),
                 meta=json.dumps(meta))
        st["saved"] += 1
        if k < int(_f("WX_VLA_SAMPLES", 3)):
            _clip(ep, os.path.join(out, f"sample_{tag}_{k:05d}.mp4"))
        print(f"WX_REPLAY saved={st['saved']} file={ep['file']} frames={len(act)} task={ep['task']!r}", flush=True)

    def step(self, actions):
        env = self.unwrapped
        n, dev = env.num_envs, env.device
        if "ep" not in st:
            st["ep"] = {e: load(env, e) for e in range(n)}
            if AUG:
                st["taug"] = R.TopAug(n, dev, jpeg_on=False)
                st["waug"] = R.TopAug(2 * n, dev, motion_blur=True, jpeg_on=False, scale=0.8)
            print(f"WX_REPLAY {len(files)} files, {n} envs -> {out}", flush=True)
        a = write_frame(env)
        result = inner_step(self, a)
        if os.environ.get("WX_REPLAY_FK", "1") == "1" and st["saved"] == 0:  # alignment log (env 0, first episode)
            ep = st["ep"][0]
            k = min(ep["k"], ep["T"] - 1)
            if k % 15 == 0:
                rec = {"k": k}
                for s, name in (("L", "robot_left"), ("R", "robot_right")):
                    rb = env.scene[name]
                    for b in ("gripper", "moving_jaw_so101_v1", "wrist", "base"):
                        bi = rb.find_bodies(b)[0]
                        if bi:
                            rec[f"{s}_{b}_p"] = (rb.data.body_pos_w.torch[0, bi[0]] - env.scene.env_origins[0]).cpu().numpy().round(5).tolist()
                            rec[f"{s}_{b}_q"] = rb.data.body_quat_w.torch[0, bi[0]].cpu().numpy().round(5).tolist()
                    rec[f"{s}_q"] = ep[f"{s}_q"][k].round(5).tolist()
                    if f"{s}_grip_pos" in ep:
                        rec[f"{s}_mj_grip"] = (ep[f"{s}_grip_pos"][k] + OFF).round(5).tolist()
                with open(os.path.join(out, "fk_check.jsonl"), "a") as fh:
                    fh.write(json.dumps(rec) + chr(10))
        top, x = obs_images(env, st, AUG)
        jt = encode_jpeg(list(top), quality=q)
        jl = encode_jpeg(list(x[:, 0]), quality=q)
        jr = encode_jpeg(list(x[:, 1]), quality=q)
        js = torch.cat([env.scene[nm].data.joint_pos.torch[:, env.scene[nm].find_joints(list(base.JOINTS), preserve_order=True)[0]]
                        for nm in ("robot_left", "robot_right")], -1).cpu().numpy()
        done = []
        for e in range(n):
            ep = st["ep"][e]
            if ep is None:
                continue
            k = min(ep["k"], ep["T"] - 1)
            ep["top"].append(jt[e].cpu().numpy().tobytes())
            ep["wl"].append(jl[e].cpu().numpy().tobytes())
            ep["wr"].append(jr[e].cpu().numpy().tobytes())
            ep["state"].append(np.r_[ep["L_q"][k, :6], ep["R_q"][k, :6], ep["L_q"][k, 6], ep["R_q"][k, 6]])
            ep["act"].append(np.r_[ep["L_cmd"][k, :6], ep["R_cmd"][k, :6], ep["L_cmd"][k, 6], ep["R_cmd"][k, 6]])
            ep["k"] += 1
            if ep["k"] >= ep["T"]:
                done.append(e)
        for e in done:
            save(e)
            if st["saved"] >= target:
                print(f"WX_REPLAY_DONE saved={st['saved']}", flush=True)
                os._exit(0)
            env._reset_idx(torch.tensor([e], device=dev))
            if AUG:
                st["taug"].reset(torch.tensor([e], device=dev))
                st["waug"].reset(torch.tensor([2 * e, 2 * e + 1], device=dev))
            nxt = load(env, e)
            if nxt is None:
                print(f"WX_REPLAY_DONE saved={st['saved']} (files used up)", flush=True)
                os._exit(0)
            st["ep"][e] = nxt
        return result

    def _clip(ep, path):
        import io

        import imageio
        from PIL import Image, ImageDraw

        H, W = max(TOP_WH[1] + 30, WR_WH[1]), TOP_WH[0] + 2 * WR_WH[0]
        vw = imageio.get_writer(path, fps=30, codec="libx264", quality=7, macro_block_size=1)
        for i in range(len(ep["top"])):
            c = Image.new("RGB", (W, H))
            c.paste(Image.open(io.BytesIO(ep["top"][i])), (0, 0))
            c.paste(Image.open(io.BytesIO(ep["wl"][i])), (TOP_WH[0], 0))
            c.paste(Image.open(io.BytesIO(ep["wr"][i])), (TOP_WH[0] + WR_WH[0], 0))
            ImageDraw.Draw(c).text((4, TOP_WH[1] + 4), ep["task"][:120], fill=(255, 255, 255))
            vw.append_data(np.asarray(c))
        vw.close()

    RslRlVecEnvWrapper.step = step
    return []
