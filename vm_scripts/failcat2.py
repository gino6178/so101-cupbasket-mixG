# categorize failed arms of mixC eval eps (c6_s5/s6/s7/s7b): parse final(obj=..,u,v,z,tilt,..) per failed arm
import json, re, collections
C = collections.Counter(); N = F = 0
import sys
for s in ("s5", "s6", "s7", "s7b"):
    for l in open(f"/home/USER/v4w/wx/v4rec_{sys.argv[1]}_{s}/episodes.jsonl"):
        e = json.loads(l); N += 1
        if e["ok"]: continue
        F += 1; ej = e.get("ej", [0])[0] > 0; cats = set()
        for a in "LR":
            for f in e["arms"][a]["fail"]:
                m = dict(re.findall(r"(\w+)=([-+\w.]+)", f))
                z, t, rd = float(m.get("z", 0)), float(m.get("tilt", 0)), float(m.get("rack_d", 0))
                if t > 0.6 and z < 0.05: cats.add("tipped")
                elif z > 0.05: cats.add("held/stuck_up")
                elif rd > 0.25: cats.add("never_moved_far")
                else: cats.add("near_basket_not_in")
        if ej: cats.add("ejection")
        for c in cats: C[c] += 1
        C["combo:" + "+".join(sorted(cats))] += 1
print("eps", N, "failed", F)
for k, v in C.most_common(): print(f"{v:4d} {k}")
