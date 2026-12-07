"""slidecmp.py <repo>...: per LeRobot repo, distribution of per-episode slide range (action dims 12,13) and episode length."""
import sys, glob, numpy as np, pyarrow.parquet as pq
for r in sys.argv[1:]:
    fs = sorted(glob.glob(f"/home/USER/v4w/lerobot/{r}/data/*/*.parquet"))
    T = pq.read_table(fs[0]).schema.names
    ak = "actions" if "actions" in T else "action"
    ext = []; L = []
    for f in fs:
        t = pq.read_table(f, columns=[ak, "episode_index"]).to_pandas()
        for e, g in t.groupby("episode_index"):
            a = np.stack(g[ak].values); L.append(len(a))
            ext.append([a[:, 12].min(), a[:, 12].max(), a[:, 13].min(), a[:, 13].max()])
    ext = np.array(ext)
    print(r, "eps", len(L), "len", np.mean(L).round(0), "| slideL min p10/p50", np.percentile(ext[:, 0], [10, 50]).round(3), "max p50/p90", np.percentile(ext[:, 1], [50, 90]).round(3),
          "| slideR min p10/p50", np.percentile(ext[:, 2], [10, 50]).round(3), "max p50/p90", np.percentile(ext[:, 3], [50, 90]).round(3))
