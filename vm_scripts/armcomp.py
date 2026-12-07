# per LeRobot part: count episodes where only one arm moves vs both (joint path of each arm from action col)
import sys, glob, os, numpy as np, pyarrow.parquet as pq, collections
roots = sys.argv[1:]
tot = collections.Counter()
for spec in roots:
    d, g = spec.split(":")
    for p in sorted(glob.glob(os.path.join(d, g))):
        c = collections.Counter()
        for f in glob.glob(os.path.join(p, "data/*/*.parquet")):
            t = pq.read_table(f, columns=["action"]).column("action").to_pylist()
            a = np.asarray(t, dtype=np.float32)
            dl = np.abs(np.diff(a[:, 0:5], axis=0)).sum(); dr = np.abs(np.diff(a[:, 6:11], axis=0)).sum()
            lo, hi = sorted([dl, dr])
            c["two" if lo > 0.25 * hi and lo > 1.0 else "one"] += 1
        tot.update({(spec.split('/')[-1][:30], k): v for k, v in c.items()})
        tot[("ALL", "one")] += c["one"]; tot[("ALL", "two")] += c["two"]
agg = collections.defaultdict(collections.Counter)
for (s, k), v in tot.items(): agg[s][k] += v
for s, c in agg.items(): print(s, dict(c))
