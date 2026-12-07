"""isegstop.py <dir>: Isaac measured stops (trace.jsonl velocities) classified by the commanded segment (trseg_*.jsonl)."""
import glob, json, os, sys
from collections import Counter, defaultdict
import numpy as np

MOVE_V = 0.15
for d in sys.argv[1:]:
    V = defaultdict(list); end = set()
    for l in open(os.path.join(d, "trace.jsonl")):
        x = json.loads(l)
        if x["r"] in end: continue
        if V[x["r"]] and x["t"] < V[x["r"]][-1]["t"]:
            end.add(x["r"]); continue
        V[x["r"]].append(x)
    G = defaultdict(dict); endg = set(); lastt = {}
    for f in glob.glob(os.path.join(d, "trseg_*.jsonl")):
        for l in open(f):
            x = json.loads(l)
            r = x["r"]
            if r in endg: continue
            if r in lastt and x["t"] < lastt[r] - 1e-6:
                endg.add(r); continue
            lastt[r] = x["t"]
            G[r][round(x["t"], 2)] = x
    C = Counter(); TT = Counter(); n = 0; still_tot = 0.0
    for r, rows in V.items():
        if r not in G: continue
        n += 1
        tk = np.array(sorted(G[r]))
        def seg_at(t):
            i = int(np.clip(np.searchsorted(tk, t), 0, len(tk) - 1))
            return G[r][tk[i]]
        t = np.array([x["t"] for x in rows])
        for a in range(2):
            st = [x["st"][a] for x in rows]
            mv = np.array([x["v"][a] > MOVE_V for x in rows])
            k = 0
            while k < len(mv) - 1:
                if mv[k] and not mv[k + 1] and st[k + 1] not in ("idle", "park", "parked"):
                    j = k + 1
                    while j < len(mv) and not mv[j]: j += 1
                    if j - k - 1 >= 5:
                        ss = [seg_at(t[q]) for q in range(k + 1, min(j, len(t)))]
                        nm = Counter(s["seg"][a] for s in ss).most_common(1)[0][0]
                        stg = Counter(s["st"][a] for s in ss).most_common(1)[0][0]
                        gate = max(s["gw"][a] for s in ss) > 0.05
                        sh = min(s["sr"][a] for s in ss) < 0.5
                        key = (stg, nm, "GATE" if gate else "", "SHIELD" if sh else "")
                        dur = t[min(j, len(t) - 1)] - t[k + 1]
                        C[key] += 1; TT[key] += dur; still_tot += dur
                    k = j
                else:
                    k += 1
    print(d, "envs", n, "stops/ep %.2f still/ep %.1fs" % (sum(C.values()) / max(n, 1), still_tot / max(n, 1)))
    for key, c in C.most_common(30):
        print(f"  {str(key):55s} {c / n:5.2f}/ep mean {TT[key] / c:5.2f}s  tot {TT[key] / n:5.2f}s/ep")
