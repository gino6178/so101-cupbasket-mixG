"""nestlist.py seed n_scan [check.jsonl]: episode indices whose layout is two cups -> same basket (same RNG as the Isaac harness)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.environ["SIMDIR"])
from mj import run as RN, scene as S
_, m = S.build(rack=False); ids = S.Ids(m)
seed, n = int(sys.argv[1]), int(sys.argv[2])
chk = {}
if len(sys.argv) > 3:
    for l in open(sys.argv[3]):
        e = json.loads(l); chk[e["ep"]] = [tuple(p) for p in e["pairs"]]
out, one, two, bad = [], [], [], 0
for e in range(n):
    rng = np.random.default_rng([seed, e])
    ep = None
    for _ in range(20):
        try:
            ep = RN.Episode(m, ids, rng, rack=False); break
        except RuntimeError:
            continue
    if e in chk and [tuple(p) for p in ep.pairs] != chk[e]: bad += 1
    if len(ep.pairs) == 2 and ep.pairs[0][1] == ep.pairs[1][1] and all(S.OBJ_TYPE[o] == 0 for o, _ in ep.pairs):
        mid = 0.5 * (ep.pan[0][0] + ep.pan[1][0]); sides = {("L" if ep.start[i][0] < mid else "R") for i, _ in ep.pairs}
        out.append(e); (two if len(sides) == 2 else one).append(e)
print(json.dumps({"seed": seed, "scan": n, "checked": len(chk), "mismatch": bad, "nest": out, "one_arm": one, "two_arm": two}))
