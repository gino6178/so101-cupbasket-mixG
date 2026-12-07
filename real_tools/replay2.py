"""replay.py <episode dir> <ckpt dir> <out npz>: open-loop replay of real frames through the JAX policy (openpi env).
Every 10th frame; two state variants: A = stored state as is, B = stored state + DQ (MuJoCo convention of the sim data)."""
import sys, os, io, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/USER/v4w/repo/sim/vla")
import rl
from PIL import Image
import serve_batch as sb
from openpi.policies import policy_config
from openpi.training import config as _config
src, ck, out = sys.argv[1:4]
DQ = np.array([0.0, 0.0, -0.111697, 0.0, 0.012822], np.float32)
OFF = np.zeros(14, np.float32); OFF[0:5] = DQ; OFF[6:11] = DQ
cfg = _config.get_config(os.environ.get("CFG", "pi05_so101_coord"))
pol = policy_config.create_trained_policy(cfg, ck)
srv = sb.Batched(pol, 16)
dec = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
res = {}
for p in sorted(glob.glob(src + "/ep_real_*.npz")):
    z = rl.load(p); m = rl.meta(z); ep = os.path.basename(p)[8:13]
    if not m["ok"]: continue
    T = len(z["phase"]); idx = np.arange(0, T, 10)
    s14 = np.concatenate([z["state"], z["state_slide"]], 1).astype(np.float32)
    req = {"top": np.stack([dec(z["jpeg_top"][i]) for i in idx]), "wrist_left": np.stack([dec(z["jpeg_wl"][i]) for i in idx]),
           "wrist_right": np.stack([dec(z["jpeg_wr"][i]) for i in idx]), "prompt": [m["task"]] * len(idx)}
    wl0, wr0 = req["wrist_left"], req["wrist_right"]
    gain = lambda a: np.clip(a.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    for v in ("C", "D", "E"):   # all with +DQ; C: gripper reading rescaled to the sim range, D: wrist images x3 gain, E: both
        st = s14[idx] + OFF
        if v in "CE":
            for g in (5, 11): st[:, g] = np.where(st[:, g] > 0, st[:, g] * 0.40 / 0.28, st[:, g] * 0.34 / 0.165)
        req["state"] = st
        req["wrist_left"], req["wrist_right"] = (gain(wl0), gain(wr0)) if v in "DE" else (wl0, wr0)
        act, ms = srv.infer(req)
        res[f"{ep}_{v}"] = act
        print(ep, v, act.shape, f"{ms:.0f} ms", flush=True)
    res[f"{ep}_idx"] = idx
np.savez_compressed(out, **res)
print("REPLAY_DONE", out)
