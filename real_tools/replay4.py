"""replay3.py <episode dir> <ckpt dir> <out npz>: open-loop replay of the real frames through a policy, with the deploy
adapter (adapter.real_to_model_state). Every 10th frame. Output actions stay in the model convention."""
import sys, os, io, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/USER/v4w/repo/sim/vla")
import rl, adapter
from PIL import Image
import serve_batch as sb
from openpi.policies import policy_config
from openpi.training import config as _config
src, ck, out = sys.argv[1:4]
pol = policy_config.create_trained_policy(_config.get_config("pi05_so101_coord"), ck)
srv = sb.Batched(pol, 16)
dec = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
res = {}
for p in sorted(glob.glob(src + "/ep_real_*.npz")):
    z = rl.load(p); m = rl.meta(z); ep = os.path.basename(p)[8:13]
    if not m["ok"]: continue
    idx = np.arange(0, len(z["phase"]), 10)
    req = {"top": np.stack([dec(z["jpeg_top"][i]) for i in idx]), "wrist_left": np.stack([dec(z["jpeg_wl"][i]) for i in idx]),
           "wrist_right": np.stack([dec(z["jpeg_wr"][i]) for i in idx]), "prompt": [m["task"]] * len(idx),
           "state": adapter.real_to_model_state(np.concatenate([z["state"], z["state_slide"]], 1))[idx]}
    sd = "R" if any("R:pick" in v for v in m["phase_names"].values()) else "L"
    base_state, base_prompt = req["state"].copy(), list(req["prompt"])
    HOME = np.array([-0.122, -0.907, 0.191, 1.477, -0.775, 0.40], np.float32)
    for v in ("F", "H", "T"):   # F: adapter only; H: + idle arm reported at the sim rest pose; T: + object colour word from the sim vocabulary
        st = base_state.copy(); pr = list(base_prompt)
        if v == "H":
            o0, osl = (0, 12) if sd == "R" else (6, 13); st[:, o0:o0 + 6] = HOME; st[:, osl] = 0.0
        if v == "T":
            oc = m["pairs"][0]["object_color"]; pr = [p.replace("blue bowl", "aqua bowl") if oc == "aqua" else p for p in pr]
        req["state"], req["prompt"] = st, pr
        act, ms = srv.infer(req)
        res[f"{ep}_{v}"] = act
    res[f"{ep}_idx"] = idx
    print(ep, act.shape, f"{ms:.0f} ms", flush=True)
np.savez_compressed(out, **res)
print("REPLAY_DONE", out)
