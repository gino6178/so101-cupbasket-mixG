import pandas as pd, numpy as np, glob, json
d = "/home/USER/v4w/lerobot_rc/so101_rc_eval"
r = pd.read_parquet(d + "/meta/returns_fail1800.parquet")
print(r.columns.tolist(), len(r)); print(r.head(3)); print(r.describe())
g = r.groupby("episode_index")
rc = [c for c in r.columns if "return" in c][0]
print("per-episode first/last/len:")
for e, x in list(g)[:12]:
    print(e, len(x), round(float(x[rc].iloc[0]), 1), round(float(x[rc].iloc[-1]), 1))
print("first 10000 rows mean/std normalised:", (r[rc].iloc[:10000] / 3599).mean(), (r[rc].iloc[:10000] / 3599).std())
