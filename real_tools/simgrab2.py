"""simgrab2.py <episode dir> <out npz> [max eps]: early frames of a recording for the exact sim-vs-real overlay:
wrist frames 1..4, top frames 4..7 (the top view lags 3 steps), states 0..7, plus later frames at 25/50/75 %."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
src, out = sys.argv[1], sys.argv[2]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 4; o = {}
for k, f in enumerate(sorted(glob.glob(src + "/ep_*.npz"))[:mx]):
    z = rl.load(f); m = rl.meta(z); T = len(z["jpeg_top"])
    for i in (1, 2, 3, 4):
        for key in ("jpeg_wl", "jpeg_wr"): o[f"e{k}_{key}_f{i}"] = np.frombuffer(bytes(z[key][i]), np.uint8)
    for i in (4, 5, 6, 7): o[f"e{k}_jpeg_top_f{i}"] = np.frombuffer(bytes(z["jpeg_top"][i]), np.uint8)
    for j, i in enumerate((T // 4, T // 2, 3 * T // 4)):
        for key in ("jpeg_top", "jpeg_wl", "jpeg_wr"): o[f"e{k}_{key}_l{j}"] = np.frombuffer(bytes(z[key][i]), np.uint8)
    o[f"e{k}_state"] = np.concatenate([np.asarray(z["state"])[:8], np.asarray(z["state_slide"])[:8]], 1)
    o[f"e{k}_meta"] = np.array(json.dumps({"task": m.get("task"), "ok": m.get("ok"), "T": T}))
np.savez(out, **o); print("SIMGRAB2", len(glob.glob(src + "/ep_*.npz")), "eps ->", out)
