"""nestbias.py: per forced aim error, how many stack placements really nest (final poses)."""
import json, math, os, glob, collections
W = "/home/USER/v4w/wx"
cat = json.load(open("/home/USER/cat7300.json"))
kind_of = {}
for k in ("cupcup_2arm", "cup_on_presorted_1task", "cup_on_presorted_2arm"):
    for e in cat.get(k, []): kind_of.setdefault(e, k)
rows = []
for f in sorted(glob.glob(W + "/v4rec_bias*/episodes.jsonl")):
    tag = f.split("/")[-2][len("v4rec_bias"):]
    n = ne = nn = 0; scene_ok = 0; why = collections.Counter(); bykind = collections.defaultdict(lambda: [0, 0])
    for l in open(f):
        e = json.loads(l)
        if "fin" not in e: continue
        n += 1; scene_ok += bool(e["ok"])
        fin = {o[0]: o for o in e["fin"]}
        done = set()
        for i, r in e.get("stk", []):
            if i in done: continue
            done.add(i); ne += 1
            _, x, y, z, t = fin[i]
            best = None
            for o in (0, 1, 2):
                if o == i: continue
                _, x2, y2, z2, t2 = fin[o]
                d = math.hypot(x - x2, y - y2)
                if best is None or d < best[0]: best = (d, z - z2, t, t2)
            d, dz, t, t2 = best
            if max(t, t2) > 0.35: w = "tipped/leaning"
            elif d < 0.007 and 0.006 < dz < 0.026: w = "NESTED"
            elif d > 0.045: w = "beside"
            else: w = "perched/other"
            why[w] += 1; nn += w == "NESTED"
            b = bykind[kind_of.get(e["ep"], "?")]; b[0] += w == "NESTED"; b[1] += 1
    rows.append((float(tag) if tag.replace(".", "").isdigit() else -1, tag, n, scene_ok, ne, nn, dict(why), {k: tuple(v) for k, v in bykind.items()}))
for _, tag, n, so, ne, nn, why, bk in sorted(rows):
    print(f"bias {tag:>4s} mm: scenes {n:3d} (harness ok {so}), stack placements {ne:3d}, NESTED {nn:3d} = {nn / max(ne, 1):.2f} | {why} | {bk}")
print("NESTBIAS_DONE")
