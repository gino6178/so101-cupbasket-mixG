"""idlestat.py <lerobot dataset dir>: how much of the training data tells the policy to stand still?
Per frame t the training target is the 30-step action chunk a[t:t+30] (arm joints/slides as deltas to state[t]).
static chunk = every arm/slide target in the chunk within TH of state[t] and gripper targets constant -> "do nothing for 1 s"."""
import glob, json, sys, numpy as np, pyarrow.parquet as pq
D = sys.argv[1]; H = 30; TH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
files = sorted(glob.glob(D + "/data/chunk-*/episode_*.parquet"))
ARM = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]; GR = [5, 11]; SL = [12, 13]
tot = stat = lead = trail = mid = 0; L = []; perarm_idle = np.zeros(2); both_move = 0; runs = []
src = {}
for i, f in enumerate(files):
    t = pq.read_table(f, columns=["observation.state", "action"]).to_pydict()
    s = np.array(t["observation.state"], np.float32); a = np.array(t["action"], np.float32); n = len(s); L.append(n)
    idx = np.minimum(np.arange(n)[:, None] + np.arange(H)[None], n - 1)  # openpi pads the chunk with the last action
    ch = a[idx]  # n,H,14
    d = np.abs(ch - s[:, None, :])
    arm = d[:, :, ARM].max((1, 2)) < TH; sl = d[:, :, SL].max((1, 2)) < TH / 10
    gr = (ch[:, :, GR].max(1) - ch[:, :, GR].min(1)).max(1) < 0.02
    st = arm & sl & gr
    tot += n; stat += st.sum()
    mv = ~st
    if mv.any():
        f0 = mv.argmax(); f1 = n - 1 - mv[::-1].argmax()
        lead += f0; trail += n - 1 - f1; mid += st[f0:f1 + 1].sum()
        x = st[f0:f1 + 1].astype(int); e = np.diff(np.r_[0, x, 0]); r = np.where(e == -1)[0] - np.where(e == 1)[0]; runs += r.tolist()
    else:
        lead += n
    # per-arm: arm considered idle for the chunk
    for k, (aj, g, sj) in enumerate((([0, 1, 2, 3, 4], 5, 12), ([6, 7, 8, 9, 10], 11, 13))):
        ia = (d[:, :, aj].max((1, 2)) < TH) & (d[:, :, sj].max(1) < TH / 10) & ((ch[:, :, g].max(1) - ch[:, :, g].min(1)) < 0.02)
        perarm_idle[k] += ia.sum()
        if k == 0: iL = ia
        else: both_move += ((~iL) & (~ia)).sum()
    b = i // 500; c = src.setdefault(b, [0, 0]); c[0] += n; c[1] += st.sum()
    if i % 500 == 0: print("..", i, len(files), flush=True)
L = np.array(L); runs = np.array(runs) if runs else np.zeros(1)
print(json.dumps({"episodes": len(files), "frames": int(tot), "len_s_mean": float(L.mean() / 30), "len_s_p10_50_90": [float(np.percentile(L, q) / 30) for q in (10, 50, 90)],
                  "static_chunk_frac": float(stat / tot), "lead_frac": float(lead / tot), "trail_frac": float(trail / tot), "mid_frac": float(mid / tot),
                  "mid_runs_n_per_ep": float(len(runs) / len(files)), "mid_run_s_p50_90_max": [float(np.percentile(runs, q) / 30) for q in (50, 90, 100)],
                  "armL_idle_frac": float(perarm_idle[0] / tot), "armR_idle_frac": float(perarm_idle[1] / tot), "both_moving_frac": float(both_move / tot),
                  "by_500eps_static": {str(k * 500): round(v[1] / v[0], 3) for k, v in sorted(src.items())}, "TH": TH}))
