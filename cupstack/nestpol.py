"""nestpol.py <tag>: true cup-on-cup nesting per scene from res["fin"] (final poses) for <tag>72 / <tag>73, plus the
teacher (bias0) on the 73 set with the SAME scene-level rule. A scene is NESTED when some cup rests in another cup
(axes < 7 mm apart, height difference 6-26 mm, both tilts < 0.35); else the worst outcome is named."""
import json, math, sys, collections
W = "/home/USER/v4w/wx"; T = sys.argv[1]
c73 = json.load(open("/home/USER/cat7300.json")); kind = {}
for k in ("cupcup_2arm", "cup_on_presorted_1task", "cup_on_presorted_2arm"):
    for e in c73.get(k, []): kind.setdefault(e, k)


def scene(e):
    fin = {o[0]: o for o in e["fin"]}; cups = [fin[o] for o in (0, 1, 2) if o in fin]
    for a in cups:
        for b in cups:
            if a is b: continue
            d = math.hypot(a[1] - b[1], a[2] - b[2]); dz = a[3] - b[3]
            if d < 0.007 and 0.006 < dz < 0.026 and max(a[4], b[4]) < 0.35: return "NESTED"
    if any(c[4] > 0.35 for c in cups): return "cup tipped/leaning"
    near = min((math.hypot(a[1] - b[1], a[2] - b[2]) for a in cups for b in cups if a is not b), default=1)
    return "perched/other" if near < 0.045 else "beside / not stacked"


for tag, name in ((T + "72", "57 two-arm cup+cup scenes (seed 7200)"), (T + "73", "64 stack scenes (seed 7300)"), ("bias0", "TEACHER, same 64 scenes")):
    try:
        L = [json.loads(l) for l in open(f"{W}/v4rec_{tag}/episodes.jsonl")]
    except OSError:
        continue
    L = [e for e in L if "fin" in e]; c = collections.Counter(scene(e) for e in L); bk = collections.defaultdict(lambda: [0, 0])
    for e in L:
        b = bk[kind.get(e["ep"], "cupcup_2arm") if tag.endswith("73") or tag == "bias0" else "cupcup_2arm"]; b[0] += scene(e) == "NESTED"; b[1] += 1
    ok = sum(bool(e["ok"]) for e in L)
    print(f"{tag:8s} {name}: episodes {len(L)}, NESTED {c['NESTED']} = {c['NESTED'] / max(len(L), 1):.2f}, harness ok {ok} | {dict(c)} | {dict((k, tuple(v)) for k, v in bk.items())}")
print("NESTPOL_DONE")
