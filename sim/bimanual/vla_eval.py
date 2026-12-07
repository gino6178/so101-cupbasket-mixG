"""Closed-loop eval of the pi0.5 VLA policy (openpi, ``pi05_so101_cupbasket``) in the cup / bowl -> basket scene.

``isaaclab play ... --external_callback isaaclab_tutorial.tasks.bimanual.vla_eval.install_vla_eval`` (wx_run.ps1
mode ``vlaeval``; the same scene settings as the ``vlarec`` data collection). The policy runs in a separate process
(sim/vla/serve_batch.py, openpi env, e.g. WSL on the RTX 4080); this callback talks to it over TCP.

Observations are made exactly as vla_record.py recorded them (``vla_record.obs_images``: D435 top resized to 320 x 180,
both wrists through the OV9732 lens grid at 224 x 168, then a JPEG round trip at the recorder's quality), state = the
12 joint positions (left 5 arm + gripper, right same), prompt = ``vla_record.instruction`` of the episode's command
(same random templates; the rng is seeded from SEED as in the recorder, so every setting gets the same instructions).
Appearance aug (TopAug) is off by default (``WX_VLAE_AUG=1``: on, as in the training data).

The policy returns 30 absolute joint targets per query; the first ``WX_VLAE_K`` are executed (receding horizon), then
the env is queried again. Arm env action = clip((target - q_now) / 0.033, -1, 1), gripper = close (-1) when the target
is below the midpoint of the closed / open targets, else open (+1). All envs that need a new chunk go to the server
in one batched request.

Only every env's FIRST episode is scored (identical initial scenes for every setting with the same SEED / WX_N); once
an env's first episode ends it holds still. Per episode (jsonl): success, termination (success / timeout / dropped),
length, per-slot milestones (grasp, lift, over, placed, released) for the commanded vessel, where the commanded vessel
ended (instructed basket / other basket / table), stack depth asked, grasp count (held-streak onsets; >= 2 = re-grasp) /
drops (held streak ended with the vessel over no basket) / re-grasps after a drop, other vessels moved or carried into
a basket. Summary json at the end. The first
``WX_VLAE_VIDEOS`` envs are filmed (top | left wrist | right wrist, as the policy sees them, instruction caption).

Env vars: WX_VLAE_HOST (127.0.0.1), WX_VLAE_PORT (8001), WX_VLAE_K (10), WX_VLAE_OUT (dir), WX_VLAE_TAG, WX_VLAE_VIDEOS
(8: film envs 0..7) or WX_VLAE_VIDEO_ENVS (list), WX_VLAE_AUG (0), WX_VLA_JPEG_Q (88), WX_VLAE_MAX_STEPS (safety stop, default episode length + 60).
"""

from __future__ import annotations

import json
import os
import pickle
import random
import socket
import struct
import sys
import time

import numpy as np
import torch

H_CHUNK = 30


class Client:
    def __init__(self, host: str, port: int, timeout: float = 600.0):
        t0 = time.time()
        while True:
            try:
                self.s = socket.create_connection((host, port), timeout=timeout)
                break
            except OSError:
                if time.time() - t0 > 600:
                    raise
                print(f"WX_VLAE waiting for policy server {host}:{port} ...", flush=True)
                time.sleep(10)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def call(self, obj):
        b = pickle.dumps(obj, protocol=4)
        self.s.sendall(struct.pack("<Q", len(b)) + b)
        (n,) = struct.unpack("<Q", self._recv(8))
        return pickle.loads(self._recv(n))

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            b = self.s.recv(min(n - len(buf), 1 << 22))
            if not b:
                raise ConnectionError("policy server closed the connection")
            buf += b
        return bytes(buf)


def install_vla_eval() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from torchvision.io import decode_jpeg, encode_jpeg

    from . import cup_basket_env_cfg as T
    from . import env_cfg as base
    from . import wx_real as R
    from . import wx_student
    from .vla_record import TOP_WH, WR_WH, instruction, obs_images

    wx_student.register()
    inner_step = RslRlVecEnvWrapper.step
    K = int(os.environ.get("WX_VLAE_K", "10"))
    # WX_VLAE_SPEED > 1: play each 30-step chunk faster - resampled (linear in time) to round(30 / speed) steps; the
    # receding horizon K shrinks the same way (the env's +-0.033 rad/step action limit still caps joint speed)
    SPEED = float(os.environ.get("WX_VLAE_SPEED", "1.0"))
    ARM_SCALE = float(os.environ.get("WX_ARM_ACTION_SCALE", "0.033"))  # = env_cfg arm action scale (speed cap)
    # WX_VLAE_PHASE: phase-dependent playback (phase_speed.py, also for the real robot): "default" or
    # "free=1.8,approach=1.0,grasp=1.0,carry=1.4,place=1.0,release=1.0"; overrides WX_VLAE_SPEED
    PHASE = os.environ.get("WX_VLAE_PHASE", "")
    N_PLAY = max(2, int(round(H_CHUNK / SPEED)))
    K = min(K, N_PLAY) if SPEED != 1.0 else K
    tag = os.environ.get("WX_VLAE_TAG", f"k{K}")
    out = os.path.expanduser(os.environ.get("WX_VLAE_OUT", os.path.join(os.getcwd(), "vla_eval")))
    os.makedirs(out, exist_ok=True)
    n_vid = int(os.environ.get("WX_VLAE_VIDEOS", "8"))
    vid_envs = [int(v) for v in os.environ.get("WX_VLAE_VIDEO_ENVS", "").split(",") if v.strip()]
    AUG = os.environ.get("WX_VLAE_AUG", "0") == "1"
    q = int(os.environ.get("WX_VLA_JPEG_Q", "88"))
    rng = random.Random(int(os.environ.get("SEED", "0")) * 1009 + 17)
    g_mid = 0.5 * (base.GRIPPER_CLOSED + base.PREGRASP_GRIPPER_POSITION)
    st: dict = {"k": 0, "t0": None, "q_ms": [], "q_srv": [], "q_model": [], "q_b": [], "sat": [0, 0], "eps": []}

    def jidx(env, arm):
        ids, _ = env.scene[arm].find_joints(list(base.JOINTS), preserve_order=True)
        return ids

    def jpeg_rt(x):  # (B, 3, H, W) uint8 cuda -> JPEG round trip (the recorder stored JPEG q) -> (B, H, W, 3) numpy
        x = x.cpu()  # Windows torchvision: no nvjpeg encode (the recorder encoded on the GPU; both are baseline JPEG q)
        enc = encode_jpeg(list(x), quality=q)
        dec = decode_jpeg(enc)
        return torch.stack(dec).permute(0, 2, 3, 1).numpy()

    def init(env):
        n, dev = env.num_envs, env.device
        st["jl"], st["jr"] = jidx(env, "robot_left"), jidx(env, "robot_right")
        st["plan"] = torch.zeros((n, H_CHUNK, 12), device=dev)
        st["idx"] = torch.full((n,), 10 ** 6, dtype=torch.long, device=dev)
        st["kexec"] = torch.full((n,), K, dtype=torch.long, device=dev)  # steps of the current chunk to execute
        if PHASE:
            from .phase_speed import PHASES, PhaseSpeed, parse_speeds

            st["ps"] = PhaseSpeed(g_mid, base.GRIPPER_CLOSED, parse_speeds("" if PHASE == "default" else PHASE), n=n)
            st["since_q"] = np.zeros(n, np.int64)
            st["phase_steps"] = np.zeros((n, 2, len(PHASES)), np.int64)
            st["speed_hist"] = []
        st["active"] = torch.ones(n, dtype=torch.bool, device=dev)
        st["len"] = torch.zeros(n, dtype=torch.long, device=dev)
        st["grasps"] = torch.zeros((n, 2), dtype=torch.long, device=dev)
        st["drops"] = torch.zeros((n, 2), dtype=torch.long, device=dev)
        st["regrasp"] = torch.zeros((n, 2), dtype=torch.long, device=dev)
        st["prev_held"] = torch.zeros((n, 2), dtype=torch.long, device=dev)
        st["prev_ok"] = torch.zeros((n, 2), dtype=torch.bool, device=dev)  # slot placed + jaws clear on the last live step
        st["snap"] = None
        if AUG:
            st["taug"] = R.TopAug(n, dev, jpeg_on=False, scale=float(os.environ.get("WX_VLA_AUG_TOP", "1.0")))
            st["waug"] = R.TopAug(2 * n, dev, motion_blur=True, jpeg_on=False,
                                  scale=float(os.environ.get("WX_VLA_AUG_WRIST", "0.8")))
        cmd = T.command(env)
        s_ = T._state(env)
        st["ep"] = {}
        for e in range(n):
            c, loc, lev = cmd[e].tolist(), s_["loc"][e].tolist(), s_["level"][e].tolist()
            txt, pairs = instruction(c, loc, lev, rng)
            st["ep"][e] = {"env": e, "task": txt, "pairs": pairs, "cmd": c, "loc0": loc,
                           "depth": s_["depth"][e].tolist()}
        st["max_steps"] = int(os.environ.get("WX_VLAE_MAX_STEPS", int(T.EPISODE_S * 30) + 60))
        st["client"] = Client(os.environ.get("WX_VLAE_HOST", "127.0.0.1"), int(os.environ.get("WX_VLAE_PORT", "8001")))
        meta = st["client"].call({"ping": 1})
        print(f"WX_VLAE server {meta}  K={K} envs={n} aug={AUG} out={out}  example task: {st['ep'][0]['task']}",
              flush=True)
        st["vw"] = {}
        st["t0"] = time.time()

    def snapshot(env):
        """Where each slot's commanded vessel is and which free vessels sit in a basket (before the step: the last one
        before a reset is the episode's end state)."""
        pos = T.objs_pos(env)
        slot_b = []
        for s in range(2):
            inb = T.in_baskets(env, T.slot_pos(env, s, pos), margin=0.0, z_above=0.05)
            slot_b.append(torch.where(inb.any(-1), inb.float().argmax(-1), -1))
        obj_b = []
        for i in range(T.N_OBJ):
            inb = T.in_baskets(env, pos[:, i], margin=0.0, z_above=0.05)
            obj_b.append(torch.where(inb.any(-1), inb.float().argmax(-1), -1))
        return torch.stack(slot_b, -1), torch.stack(obj_b, -1)

    def video_frame(e, top, x, ep, t):
        from PIL import Image, ImageDraw

        Hh = max(TOP_WH[1] + 34, WR_WH[1])
        W = TOP_WH[0] + 2 * WR_WH[0]
        cv = Image.new("RGB", (W, Hh))
        cv.paste(Image.fromarray(top), (0, 0))
        cv.paste(Image.fromarray(x[0]), (TOP_WH[0], 0))
        cv.paste(Image.fromarray(x[1]), (TOP_WH[0] + WR_WH[0], 0))
        d = ImageDraw.Draw(cv)
        txt = ep["task"]
        d.text((4, TOP_WH[1] + 2), txt[:110], fill=(255, 255, 255))
        if len(txt) > 110:
            d.text((4, TOP_WH[1] + 16), txt[110:220], fill=(255, 255, 255))
        d.text((TOP_WH[0] + 4, WR_WH[1] + 2), f"pi0.5 K={K}  t={t / 30:5.1f}s", fill=(200, 200, 200))
        return np.asarray(cv)

    def finish_video(e, ep, frame):
        import imageio
        from PIL import Image, ImageDraw

        vw = st["vw"].pop(e, None)
        if vw is None:
            return
        im = Image.fromarray(frame.copy())
        d = ImageDraw.Draw(im)
        lab = "SUCCESS" if ep["success"] else f"FAIL ({ep['end']})"
        d.rectangle((0, 0, 150, 22), fill=(0, 0, 0))
        d.text((6, 5), lab, fill=(60, 255, 60) if ep["success"] else (255, 70, 70))
        last = np.asarray(im)
        for _ in range(30):
            vw[0].append_data(last)
        vw[0].close()
        dst = os.path.join(out, f"{tag}_env{e:02d}_{'success' if ep['success'] else 'fail'}.mp4")
        if os.path.exists(dst):
            os.remove(dst)
        os.replace(vw[1], dst)
        ep["video"] = dst

    def step(self, actions):
        env = self.unwrapped
        n, dev = env.num_envs, env.device
        if st["t0"] is None:
            init(env)
        ql = env.scene["robot_left"].data.joint_pos[:, st["jl"]]
        qr = env.scene["robot_right"].data.joint_pos[:, st["jr"]]
        qr = qr.torch if hasattr(qr, "torch") else qr
        ql = ql.torch if hasattr(ql, "torch") else ql
        state = torch.cat((ql, qr), -1).float()
        need = st["active"] & (st["idx"] >= st["kexec"])
        vids = [e for e in (vid_envs or range(min(n_vid, n))) if e < n and bool(st["active"][e])]
        top = x = None
        if bool(need.any()) or vids:
            top, x = obs_images(env, st, AUG)
        if bool(need.any()):
            ids = need.nonzero().squeeze(-1)
            t = time.time()
            req = {"top": jpeg_rt(top[ids]), "wrist_left": jpeg_rt(x[ids, 0]), "wrist_right": jpeg_rt(x[ids, 1]),
                   "state": state[ids].cpu().numpy().astype(np.float32),
                   "prompt": [st["ep"][e]["task"] for e in ids.tolist()]}
            rep = st["client"].call(req)
            st["q_ms"].append(1000 * (time.time() - t))
            st["q_srv"].append(rep["total_ms"])
            st["q_model"].append(rep["infer_ms"])
            st["q_b"].append(len(ids))
            plan = torch.as_tensor(rep["actions"], device=dev, dtype=torch.float32)
            if SPEED != 1.0:
                pos = torch.arange(N_PLAY, device=dev, dtype=torch.float32) * SPEED
                i0 = pos.floor().long().clamp(max=H_CHUNK - 1)
                i1 = (i0 + 1).clamp(max=H_CHUNK - 1)
                w = (pos - i0.float()).clamp(0, 1)[None, :, None]
                fast = plan[:, i0] * (1 - w) + plan[:, i1] * w
                plan = torch.cat((fast, fast[:, -1:].expand(-1, H_CHUNK - N_PLAY, -1)), 1)
            if PHASE:
                from .phase_speed import PHASES, resample

                ids_np = ids.cpu().numpy()
                raw_np = np.asarray(rep["actions"], np.float64)
                sp, ph = st["ps"](state[ids].cpu().numpy(), raw_np, st["since_q"][ids_np], ids_np)
                fast, n_play = resample(raw_np, sp)
                plan = torch.as_tensor(fast, device=dev, dtype=torch.float32)
                kx = np.minimum(K, n_play)
                st["kexec"][ids] = torch.as_tensor(kx, device=dev, dtype=torch.long)
                st["since_q"][ids_np] = 0
                for r, e in enumerate(ids_np):
                    for arm in range(2):
                        st["phase_steps"][e, arm, PHASES.index(ph[r, arm])] += kx[r]
                st["speed_hist"] += sp.tolist()
                st.setdefault("travel_hist", []).extend(st["ps"].last_travel.reshape(-1).tolist())
            st["plan"][ids] = plan
            st["idx"][ids] = 0
            if len(st["q_ms"]) % 20 == 1:
                print(f"WX_VLAE query {len(st['q_ms'])} step {st['k']}: batch {len(ids)}, round trip "
                      f"{st['q_ms'][-1]:.0f} ms (server {rep['total_ms']:.0f}, model {rep['infer_ms']:.0f})", flush=True)
        tgt = st["plan"][torch.arange(n, device=dev), st["idx"].clamp(max=H_CHUNK - 1)]
        a = torch.zeros((n, 12), device=dev)
        for o in (0, 6):
            raw = (tgt[:, o:o + 5] - state[:, o:o + 5]) / ARM_SCALE
            act_rows = st["active"]
            st["sat"][0] += int((raw[act_rows].abs() > 1).sum())
            st["sat"][1] += int(raw[act_rows].numel())
            a[:, o:o + 5] = raw.clamp(-1, 1)
            a[:, o + 5] = torch.where(tgt[:, o + 5] < g_mid, -1.0, 1.0)
        hold = ~st["active"]
        a[hold] = 0.0
        a[hold, 5] = torch.where(state[hold, 5] < g_mid, -1.0, 1.0)
        a[hold, 11] = torch.where(state[hold, 11] < g_mid, -1.0, 1.0)
        st["idx"] += 1
        if PHASE:
            st["since_q"] += st["active"].cpu().numpy().astype(np.int64)
        st["snap"] = snapshot(env)
        for e in vids:
            if e not in st["vw"]:
                import imageio

                tmp = os.path.join(out, f"_{tag}_env{e:02d}.mp4")
                st["vw"][e] = (imageio.get_writer(tmp, fps=30, codec="libx264", quality=7, macro_block_size=1), tmp)
            fr = video_frame(e, top[e].permute(1, 2, 0).cpu().numpy(), x[e].permute(0, 2, 3, 1).cpu().numpy(),
                             st["ep"][e], int(st["len"][e]))
            # libx264 / yuv420p needs even width and height (macro_block_size=1 does not pad); the caption height
            # depends on the instruction length, so a frame can be odd-sized
            fr = np.pad(fr, ((0, fr.shape[0] % 2), (0, fr.shape[1] % 2), (0, 0)), mode="edge")
            st["vw"][e][0].append_data(fr)
            st["ep"][e]["_last"] = fr
        result = inner_step(self, a)
        st["len"] += st["active"].long()
        dones = result[2].bool()
        # grasp / drop / re-grasp events per slot (held streak of the commanded vessel, as the grasp milestone)
        p = T.progress(env)
        hc = p.held_count
        placed = torch.stack([p.stage(s, "placed") for s in range(2)], -1)
        live = st["active"] & ~dones
        new_g = (hc >= 3) & (st["prev_held"] < 3) & live.unsqueeze(-1)
        st["regrasp"] += (new_g & (st["drops"] > 0)).long()
        st["grasps"] += new_g.long()
        # drop = held streak ends while the vessel is over no basket (lowering into a basket also ends the streak)
        lost = (st["prev_held"] >= 3) & (hc < 3) & ~placed & (st["snap"][0] < 0) & live.unsqueeze(-1)
        st["drops"] += lost.long()
        st["prev_held"] = torch.where(live.unsqueeze(-1), hc, st["prev_held"])
        ids = (dones & st["active"]).nonzero().squeeze(-1).tolist()
        if ids:
            ext = result[3]
            to = ext.get("time_outs") if isinstance(ext, dict) else None
            if to is None:
                to = env.termination_manager.time_outs
            try:
                dr = env.termination_manager.get_term("dropped")
            except Exception:
                dr = torch.zeros_like(dones)
            slot_b, obj_b = st["snap"]
            for e in ids:
                ep = st["ep"][e]
                fin = env._bi_final[e].tolist()
                ep["success"] = bool(fin[-1])
                ep["end"] = "success" if fin[-1] else ("timeout" if bool(to[e]) else ("dropped" if bool(dr[e]) else "other"))
                ep["steps"] = int(st["len"][e])
                ep["flags"] = dict(zip(T.FLAGS, [bool(v) for v in fin[:-1]]))
                slots = []
                for s in range(2):
                    k_, j_, act = ep["cmd"][s]
                    if not act:
                        continue
                    fb = int(slot_b[e, s])
                    ms = {m: ep["flags"][f"{'LR'[s]}_{m}"] for m in T._STAGES}
                    slots.append({"slot": "LR"[s], "object": T.OBJ_NAMES[k_], "basket": j_, "depth": int(ep["depth"][s]),
                                  **ms, "final_basket": fb,
                                  "where": "instructed" if fb == j_ else ("other_basket" if fb >= 0 else "not_in_basket"),
                                  "grasps": int(st["grasps"][e, s]), "drops": int(st["drops"][e, s]),
                                  "regrasps": int(st["regrasp"][e, s]),
                                  # still placed with the jaws clear right before the episode ended (success needs
                                  # both slots like that at the same time, for a while)
                                  "ok_at_end": bool(st["prev_ok"][e, s])})
                ep["slots"] = slots
                cmd_objs = {c[0] for c in ep["cmd"] if c[2]}
                ep["free_into_basket"] = [T.OBJ_NAMES[i] for i in range(T.N_OBJ)
                                          if i not in cmd_objs and ep["loc0"][i] < 0 and int(obj_b[e, i]) >= 0]
                ep["other_moved"] = ep["flags"]["other_moved"]
                if PHASE:
                    from .phase_speed import PHASES

                    ep["phase_steps"] = {"LR"[arm]: {ph_: int(v) for ph_, v in zip(PHASES, st["phase_steps"][e, arm])}
                                         for arm in range(2)}
                last = ep.pop("_last", None)
                if last is not None:
                    finish_video(e, ep, last)
                st["eps"].append(ep)
                with open(os.path.join(out, f"{tag}_episodes.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(ep) + "\n")
            st["active"][ids] = False
            ok = sum(ep["success"] for ep in st["eps"])
            print(f"WX_VLAE done {len(st['eps'])}/{n}: success {ok}/{len(st['eps'])}  step {st['k']}  "
                  f"wall {time.time() - st['t0']:.0f} s", flush=True)
        if hasattr(p, "slot_stable"):  # after the done handling: done envs keep their last live value
            st["prev_ok"] = torch.where(live.unsqueeze(-1), p.slot_stable > 0, st["prev_ok"])
        st["k"] += 1
        if not bool(st["active"].any()) or st["k"] >= st["max_steps"]:
            summarize(env)
            os._exit(0)
        return result

    def summarize(env):
        from .phase_speed import PHASES as PHASES_

        for e in list(st["vw"]):  # safety stop: close the clips of episodes still running
            vw, tmp = st["vw"].pop(e)
            vw.close()
            os.replace(tmp, os.path.join(out, f"{tag}_env{e:02d}_unfinished.mp4"))
        eps = st["eps"]
        n = len(eps)
        wall = time.time() - st["t0"]
        rate = lambda xs: round(sum(xs) / max(len(xs), 1), 3)  # noqa: E731
        slots = [s for ep in eps for s in ep["slots"]]
        funnel = {m: rate([s[m] for s in slots]) for m in T._STAGES}
        by_arm = {a: {m: rate([s[m] for s in slots if s["slot"] == a]) for m in T._STAGES} | {"n": sum(s["slot"] == a for s in slots)}
                  for a in "LR"}
        where = {w: rate([s["where"] == w for s in slots]) for w in ("instructed", "other_basket", "not_in_basket")}
        stack = [s for s in slots if s["depth"] > 0]
        flat = [s for s in slots if s["depth"] == 0]
        dropped = [s for s in slots if s["drops"] > 0]
        summ = {
            "tag": tag, "K": K, "speed": SPEED, "arm_scale": ARM_SCALE, "episodes": n, "envs": env.num_envs, "seed": os.environ.get("SEED"), "aug": AUG,
            "success": rate([ep["success"] for ep in eps]),
            "success_single": rate([ep["success"] for ep in eps if len(ep["slots"]) == 1]),
            "success_pair": rate([ep["success"] for ep in eps if len(ep["slots"]) == 2]),
            "n_single_pair": [sum(len(ep["slots"]) == 1 for ep in eps), sum(len(ep["slots"]) == 2 for ep in eps)],
            "end": {k: sum(ep["end"] == k for ep in eps) for k in ("success", "timeout", "dropped", "other")},
            "slot_funnel": funnel, "slot_funnel_by_arm": by_arm, "n_slots": len(slots),
            "slot_final_location": where,
            "slot_placed_stack_vs_floor": {"stack(depth>0)": rate([s["placed"] for s in stack]), "n_stack": len(stack),
                                           "floor(depth=0)": rate([s["placed"] for s in flat]), "n_floor": len(flat)},
            "other_moved": rate([ep["other_moved"] for ep in eps]),
            "free_vessel_into_basket": rate([bool(ep["free_into_basket"]) for ep in eps]),
            "recovery": {"slots_with_drop": len(dropped), "regrasped": sum(s["regrasps"] > 0 for s in dropped),
                         "placed_after_drop": sum(s["placed"] for s in dropped),
                         "mean_grasps_per_slot": rate([s["grasps"] for s in slots])},
            "mean_steps": round(float(np.mean([ep["steps"] for ep in eps])), 1) if eps else 0,
            "arm_action_saturation": round(st["sat"][0] / max(st["sat"][1], 1), 3),
            "phase": ({"speeds": st["ps"].speeds, "move_far": st["ps"].move_far,
                       "chunk_travel_rad_p10_50_90": [round(float(v), 3) for v in np.percentile(st["travel_hist"], [10, 50, 90])]
                       if st.get("travel_hist") else None,
                       "mean_chunk_speed": round(float(np.mean(st["speed_hist"])), 3)
                       if st["speed_hist"] else None,
                       "step_share": {ph_: round(float(st["phase_steps"][:, :, i].sum() / max(st["phase_steps"].sum(), 1)), 3)
                                      for i, ph_ in enumerate(PHASES_)}}
                      if PHASE else None),
            "latency": {"queries": len(st["q_ms"]), "mean_batch": round(float(np.mean(st["q_b"])), 1) if st["q_b"] else 0,
                        "round_trip_ms_mean": round(float(np.mean(st["q_ms"])), 1) if st["q_ms"] else 0,
                        "round_trip_ms_p90": round(float(np.percentile(st["q_ms"], 90)), 1) if st["q_ms"] else 0,
                        "server_ms_mean": round(float(np.mean(st["q_srv"])), 1) if st["q_srv"] else 0,
                        "model_ms_mean": round(float(np.mean(st["q_model"])), 1) if st["q_model"] else 0,
                        "per_env_query_ms": round(float(np.sum(st["q_ms"]) / max(np.sum(st["q_b"]), 1)), 1)},
            "wall_s": round(wall, 1), "steps": st["k"],
            "sim_steps_per_s": round(st["k"] / wall, 2),
            "realtime_factor_per_env": round(st["k"] / wall / 30.0, 3),
            "videos": [ep.get("video") for ep in eps if ep.get("video")],
        }
        with open(os.path.join(out, f"{tag}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, indent=1)
        print("WX_VLAE_RESULT " + json.dumps(summ), flush=True)

    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]
