"""simstats.py <lerobot root> <out npz> [n episodes]: a sample of the SIM training data for the sim-vs-real comparison."""
import sys, io, json, numpy as np, pandas as pd, av
from multiprocessing import Pool
from PIL import Image
root, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
eps = [json.loads(l) for l in open(f"{root}/meta/episodes.jsonl")]
sim = [e for e in eps if e["episode_index"] < 5896]
rng = np.random.default_rng(0); pick = sorted(rng.choice(len(sim), N, replace=False).tolist())
def frames(path, idx):
    idx = sorted(set(int(i) for i in idx)); res = {}
    with av.open(path) as c:
        for k, f in enumerate(c.decode(video=0)):
            if k in idx: res[k] = f.to_ndarray(format="rgb24")
            if k >= idx[-1]: break
    return res
def jpg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=92); return b.getvalue()
def work(i):
    e = sim[i]; ei = e["episode_index"]; ch = ei // 1000
    df = pd.read_parquet(f"{root}/data/chunk-{ch:03d}/episode_{ei:06d}.parquet")
    st = np.stack(df["observation.state"].to_numpy()).astype(np.float32); ac = np.stack(df["action"].to_numpy()).astype(np.float32)
    r = {"ei": ei, "task": e["tasks"][0], "st": st, "ac": ac, "hold": {}}
    v = f"{root}/videos/chunk-{ch:03d}/{{}}/episode_{ei:06d}.mp4"
    # a frame where an arm holds an object (gripper closed for 40 frames, mid of the first such run), per arm
    want = {"L": [0], "R": [0]}
    for sd, g in (("L", 5), ("R", 11)):
        c = st[:, g] < -0.2; run = 0
        for t in range(len(c)):
            run = run + 1 if c[t] else 0
            if run == 40: want[sd].append(t); r["hold"][sd] = t; break
    top_idx = [0] + [t for t in (r["hold"].get("L"), r["hold"].get("R")) if t is not None]
    ft = frames(v.format("observation.images.top"), top_idx)
    r["top0"] = jpg(ft[0]); r["toph"] = {t: jpg(ft[t]) for t in top_idx[1:] if t in ft}
    for sd, key in (("L", "observation.images.wrist_left"), ("R", "observation.images.wrist_right")):
        fw = frames(v.format(key), want[sd])
        r["w0" + sd] = fw[0]; r["wh" + sd] = fw.get(r["hold"].get(sd))
    return r
if __name__ == "__main__":
    with Pool(24) as p: R = p.map(work, pick, chunksize=4)
    o = {"ei": np.array([r["ei"] for r in R]), "len": np.array([len(r["st"]) for r in R]), "st": np.concatenate([r["st"] for r in R]),
         "ac": np.concatenate([r["ac"] for r in R]), "tasks": np.array([r["task"] for r in R]),
         "all_tasks": np.array([e["tasks"][0] for e in sim]), "all_len": np.array([e["length"] for e in sim])}
    o["top0"] = np.frombuffer(b"".join(r["top0"] for r in R[:160]), np.uint8); o["top0_n"] = np.array([len(r["top0"]) for r in R[:160]])
    for sd in "LR":
        o["w0mean" + sd] = np.mean([r["w0" + sd] for r in R], 0).astype(np.float32)
        o["w0s" + sd] = np.stack([r["w0" + sd] for r in R[:24]])
        H = [(r["wh" + sd], r["hold"][sd], k) for k, r in enumerate(R) if r["wh" + sd] is not None]
        o["whmean" + sd] = np.mean([h[0] for h in H], 0).astype(np.float32); o["whs" + sd] = np.stack([h[0] for h in H[:24]])
        o["hold" + sd] = np.array([[h[2], h[1]] for h in H])
    th = [(k, t, b) for k, r in enumerate(R[:60]) for t, b in r["toph"].items()]
    o["toph"] = np.frombuffer(b"".join(b for _, _, b in th), np.uint8); o["toph_n"] = np.array([len(b) for _, _, b in th]); o["toph_kt"] = np.array([[k, t] for k, t, _ in th])
    np.savez_compressed(out, **o); print("SIMSTATS_DONE", len(R), o["st"].shape)
