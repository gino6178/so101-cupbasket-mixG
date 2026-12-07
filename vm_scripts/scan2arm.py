# scan2arm.py <seed> <n>: which V4 episode indices are two-arm (as oracle_cup_basket_v4.make_layout + Episode arm rule)
import os, sys, json
W = "/home/USER/v4w"
for l in open(f"{W}/cb3_geo.env"):
    if "=" in l: k, v = l.strip().split("=", 1); os.environ.setdefault(k, v)
os.environ.update(V4_REPO=f"{W}/repo", MJ_SO101=f"{W}/carry/ext/sim2real/assets/so101/so101_new_calib.xml",
                  MJ_FINRAY_DIR=f"{W}/carry/assets/finray", MJ_RAND_PHYS="1", MJ_RAND_BASE="0", BITIDY_CB_RACK="0")
os.environ.setdefault("MJ_FINRAY", "prb")
sys.path.insert(0, f"{W}/repo")
import numpy as np
from sim.mj import run as R, scene as S
_, m = S.build(rack=False); ids = S.Ids(m)
seed, n = int(sys.argv[1]), int(sys.argv[2])
two = []
for e in range(n):
    rng = np.random.default_rng([seed, e])
    for _ in range(20):
        try: ep = R.Episode(m, ids, rng, rack=False, video_all=False); break
        except RuntimeError: continue
    pan = list(ep.pan); sides = set()
    for i, j in ep.pairs:
        sides.add("L" if ep.start[i][0] < 0.5 * (pan[0][0] + pan[1][0]) else "R")
    if len(sides) == 2: two.append(e)
print(json.dumps({"seed": seed, "n": n, "two": two}))
