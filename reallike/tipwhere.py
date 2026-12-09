import json, glob, collections, math
for tag, nm in (("nU", "mixU step 3000"), ("nV", "mixT")):
    T = collections.defaultdict(list)
    for l in open(glob.glob("/home/USER/v4w/wx/ptrace_%s/*.jsonl" % tag)[0]):
        r = json.loads(l); T[r["ep"]].append(r)
    c = collections.Counter(); n = 0
    for ep, R in T.items():
        last = {}; first_tip = {}
        for r in R:
            for o in r["o"]:
                if o[5] > 0.35 and o[0] not in first_tip:
                    other = [p for k, p in last.items() if k != o[0]]
                    d = math.hypot(o[2] - other[0][2], o[3] - other[0][3]) if other else 9.0
                    lifted = any(q["o"] and any(x[0] == o[0] and x[4] > 0.04 for x in q["o"]) for q in R if q["t"] < r["t"])
                    first_tip[o[0]] = (r["t"], o[4], d, lifted)
                last[o[0]] = o
        fin = list(last.values())
        if max(o[5] for o in fin) <= 0.35: continue
        n += 1
        o_id = max(fin, key=lambda o: o[5])[0]; t, z, d, lifted = first_tip.get(o_id, (0, 0, 9, False))
        if not lifted: k = "knocked over before it was ever lifted (at the pick)"
        elif d < 0.045: k = "tipped at the stack (within 4.5 cm of the other cup)"
        else: k = "tipped after being lifted, away from the other cup (dropped / at the basket edge)"
        c[k] += 1
    print(nm, "episodes with a tipped cup:", n, dict(c))
