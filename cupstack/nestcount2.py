import json, glob, collections, math
PITCH_LO, PITCH_HI = 0.006, 0.026
for tag, nm in (("nU", "mixU step 3000 alone"), ("nV", "mixT alone")):
    last = {}; ok = {}; pairs = {}
    fs = glob.glob("/home/USER/v4w/wx/ptrace_%s/*.jsonl" % tag)
    for l in open(fs[0]):
        r = json.loads(l); d_ = last.setdefault(r["ep"], {})
        for o in r["o"]: d_[o[0]] = o
    for l in open("/home/USER/v4w/wx/v4rec_%s/episodes.jsonl" % tag):
        e = json.loads(l); ok[e["ep"]] = bool(e["ok"]); pairs[e["ep"]] = e["pairs"]
    cc = [k for k, p in pairs.items() if len(p) == 2 and p[0][1] == p[1][1] and p[0][0] < 3 and p[1][0] < 3]
    c = collections.Counter()
    for k in cc:
        r = last.get(k, {})
        if len(r) < 2: c["no pose"] += 1; continue
        (o1, b1, x1, y1, z1, t1), (o2, b2, x2, y2, z2, t2) = list(r.values())[:2]
        dxy = math.hypot(x1 - x2, y1 - y2); dz = abs(z1 - z2)
        if max(t1, t2) > 0.35: kind = "a cup tipped / leaning"
        elif dxy < 0.007 and PITCH_LO < dz < PITCH_HI: kind = "NESTED"
        elif dxy > 0.045 and max(z1, z2) < 0.012: kind = "both upright in the basket, side by side"
        else: kind = "other (perched / still carried / not finished)"
        c[kind] += 1; c[(kind, ok[k])] += 1
    print("%s: %d cup+cup scenes of %d episodes; harness ok %d" % (nm, len(cc), len(pairs), sum(ok[k] for k in cc)))
    for kind in ("NESTED", "both upright in the basket, side by side", "a cup tipped / leaning", "other (perched / still carried / not finished)", "no pose"):
        print("    %-48s %2d  (harness ok: %d)" % (kind, c[kind], c[(kind, True)]))
