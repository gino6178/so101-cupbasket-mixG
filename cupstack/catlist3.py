"""catlist3.py seed n_scan: scenes with a CUP stack (commanded cup into a basket whose cup zone will hold another cup:
a second commanded cup or a pre-sorted one). Needs the harness environment (incl. MJ_PRESORT_P)."""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.environ["SIMDIR"])
from mj import run as RN, scene as S
_, m = S.build(rack=False); ids = S.Ids(m)
seed, n = int(sys.argv[1]), int(sys.argv[2]); out = collections.defaultdict(list)
for e in range(n):
    rng = np.random.default_rng([seed, e]); ep = None
    for _ in range(20):
        try:
            ep = RN.Episode(m, ids, rng, rack=False, video_all=False); break
        except RuntimeError:
            continue
    if ep is None: continue
    cupj = [j for o, j in ep.pairs if S.OBJ_TYPE[o] == 0]
    pre = [jb for i, jb in getattr(ep, "presorted", []) if S.OBJ_TYPE[i] == 0]
    mid = 0.5 * (ep.pan[0][0] + ep.pan[1][0]); sides = {("L" if ep.start[i][0] < mid else "R") for i, _ in ep.pairs}
    if len(cupj) == 2 and cupj[0] == cupj[1]: out["cupcup_" + ("2arm" if len(sides) == 2 else "1arm")].append(e)
    elif any(j in pre for j in cupj): out["cup_on_presorted_" + ("1task" if len(ep.pairs) == 1 else ("2arm" if len(sides) == 2 else "1arm2"))].append(e)
print(json.dumps({"seed": seed, "scan": n, **out}))
