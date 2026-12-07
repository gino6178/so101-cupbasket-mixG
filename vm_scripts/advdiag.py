"""advdiag.py: are the RECAP advantage labels informative? positive rate of rollout frames split by episode outcome / phase."""
import pandas as pd, numpy as np, glob
d = "/home/USER/v4w/lerobot_rc/so101_rc"
a = pd.read_parquet(d + "/meta/advantages_fail1800_N30_q30.parquet")
print(a.columns.tolist()); print(a.head(2).to_string())
r = pd.read_parquet(d + "/meta/returns_fail1800.parquet")[["episode_index", "frame_index", "return"]]
a = a.merge(r, on=["episode_index", "frame_index"], suffixes=("", "_r"))
ep = a.groupby("episode_index")
fail = ep["return"].transform("min") <= -1800 - 1e-6
fail = ep["return"].transform("max") < -1  # failed episodes end at -1800, successes end at 0
a["fail"] = fail; a["len"] = ep["frame_index"].transform("max") + 1; a["ph"] = (a.frame_index / a.len * 5).astype(int).clip(0, 4)
lab = "advantage"; cont = "advantage_continuous" if "advantage_continuous" in a else None
print("episodes", a.episode_index.nunique(), "failed", a[a.fail].episode_index.nunique())
print("positive rate: success eps %.3f | failed eps %.3f" % (a[~a.fail][lab].mean(), a[a.fail][lab].mean()))
print("by fifth of episode (success):", a[~a.fail].groupby("ph")[lab].mean().round(3).tolist())
print("by fifth of episode (failed): ", a[a.fail].groupby("ph")[lab].mean().round(3).tolist())
if cont:
    print("continuous adv mean: success %.4f failed %.4f; std %.4f" % (a[~a.fail][cont].mean(), a[a.fail][cont].mean(), a[cont].std()))
for c in ("value_current",):
    if c in a:
        print("V(o_t) at frame<30: success %.3f failed %.3f (true return %.3f / %.3f)" % (a[(~a.fail) & (a.frame_index < 30)][c].mean(), a[a.fail & (a.frame_index < 30)][c].mean(), a[(~a.fail) & (a.frame_index < 30)]["return"].mean() / 3599, a[a.fail & (a.frame_index < 30)]["return"].mean() / 3599))
        print("V mae vs return: success %.3f failed %.3f" % ((a[~a.fail][c] - a[~a.fail]["return"] / 3599).abs().mean(), (a[a.fail][c] - a[a.fail]["return"] / 3599).abs().mean()))
# success episodes: fast vs slow quartile
s = a[~a.fail]; q = s.groupby("episode_index")["len"].first(); lo, hi = q.quantile(.25), q.quantile(.75)
print("success eps positive rate: fastest quarter %.3f | slowest quarter %.3f" % (s[s.len <= lo][lab].mean(), s[s.len >= hi][lab].mean()))
