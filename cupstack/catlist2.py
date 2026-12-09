"""catlist2.py seed n_scan [verify eps...]: scene categories exactly as the Isaac harness draws them (same env needed)."""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.environ["SIMDIR"])
from mj import run as RN, scene as S
_, m = S.build(rack=False); ids = S.Ids(m)
seed, n = int(sys.argv[1]), int(sys.argv[2]); ver = [int(v) for v in sys.argv[3:]]
out = collections.defaultdict(list)
for e in range(n):
    rng = np.random.default_rng([seed, e]); ep = None
    for _ in range(20):
        try:
            ep = RN.Episode(m, ids, rng, rack=False, video_all=False); break
        except RuntimeError:
            continue
    if ep is None: continue
    if e in ver: print("VERIFY", seed, e, [list(map(int, p)) for p in ep.pairs], file=sys.stderr)
    by = collections.defaultdict(list)
    for o, b in ep.pairs: by[b].append(S.OBJ_TYPE[o])
    mid = 0.5 * (ep.pan[0][0] + ep.pan[1][0]); sides = {("L" if ep.start[i][0] < mid else "R") for i, _ in ep.pairs}
    arm = "2arm" if len(sides) == 2 else "1arm"
    c = "cupcup" if any(sum(t == 0 for t in v) >= 2 for v in by.values()) else ("bowlbowl" if any(sum(t != 0 for t in v) >= 2 for v in by.values()) else "x")
    out[c + "_" + arm].append(e)
print(json.dumps({"seed": seed, "scan": n, **out}))
