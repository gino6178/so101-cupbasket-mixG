"""simgrab3.py <episode npz> <out npz> <frames comma list>: JPEG bytes of the three views + state at the given frames."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
z = rl.load(sys.argv[1]); T = len(z["jpeg_top"]); o = {"T": np.array(T)}
for i in [int(v) for v in sys.argv[3].split(",")]:
    if i >= T: continue
    for key in ("jpeg_top", "jpeg_wl", "jpeg_wr"): o[f"{key}_{i}"] = np.frombuffer(bytes(z[key][i]), np.uint8)
o["state"] = np.concatenate([np.asarray(z["state"]), np.asarray(z["state_slide"])], 1)
np.savez(sys.argv[2], **o); print("SIMGRAB3", T, "frames ->", sys.argv[2])
