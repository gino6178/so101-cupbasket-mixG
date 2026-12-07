"""simgrab.py <episode dir> <out npz> [max eps]: a small sample of a recording for the sim-vs-real camera check.
Per episode: JPEG bytes of the top / wrist views at frames 0, 25 %, 50 %, 75 %; the state at those frames; the task."""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl

src, out = sys.argv[1], sys.argv[2]
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 16
o = {}
for k, f in enumerate(sorted(glob.glob(src + "/ep_*.npz"))[:mx]):
    z = rl.load(f); m = rl.meta(z); T = len(z["jpeg_top"])
    idx = [6, T // 4, T // 2, 3 * T // 4]  # frames 0-2 of the top view still show the scene before the reset (camera latency model)
    for key in ("jpeg_top", "jpeg_wl", "jpeg_wr"):
        for j, i in enumerate(idx):
            o[f"e{k}_{key}_{j}"] = np.frombuffer(bytes(z[key][i]), np.uint8)
    o[f"e{k}_state"] = np.asarray(z["state"])[idx]
    o[f"e{k}_meta"] = np.array(json.dumps({"task": m.get("task"), "pairs": m.get("pairs"), "ok": m.get("ok"), "T": T}))
np.savez(out, **o)
print("SIMGRAB", len(glob.glob(src + "/ep_*.npz")), "eps ->", out)
