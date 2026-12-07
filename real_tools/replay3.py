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
    act, ms = srv.infer(req)
    res[f"{ep}_F"] = act; res[f"{ep}_idx"] = idx
    print(ep, act.shape, f"{ms:.0f} ms", flush=True)
np.savez_compressed(out, **res)
print("REPLAY_DONE", out)
