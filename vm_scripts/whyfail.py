"""whyfail.py <label>=<tag>[+tag] ...: two-arm episodes split by destination (same basket vs different baskets) and
failed-task kind x location (u,v = offset from the target slot; near = |u|,|v| < 6 cm)."""
import json, re, sys, collections
def load(t):
    try: return [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    except FileNotFoundError: return []
for spec in sys.argv[1:]:
    lab, tags = spec.split("=", 1); E = [e for t in tags.split("+") for e in load(t)]
    E = [e for e in E if sum(len(v["tasks"]) > 0 for v in e["arms"].values()) == 2]
    if not E: print(lab, "none"); continue
    row = []
    for same in (True, False):
        S = [e for e in E if (e["pairs"][0][1] == e["pairs"][1][1]) == same]
        row.append(f"{'same' if same else 'diff'}-basket n={len(S)} succ={sum(e['ok'] for e in S) / max(1, len(S)):.2f}")
    C = collections.Counter()
    for e in E:
        same = e["pairs"][0][1] == e["pairs"][1][1]
        for s, v in e["arms"].items():
            for f in v["fail"]:
                d = dict(re.findall(r"(\w+)=([-+\d.]+)", f)); z, tilt = float(d.get("z", 0)), float(d.get("tilt", 0))
                u, w = abs(float(d.get("u", 9))), abs(float(d.get("v", 9)))
                kind = "stuck" if z > 0.06 else ("tipped" if tilt > 0.8 else "upright")
                loc = "at_basket" if (u < 0.06 and w < 0.06) else "away"
                C[(kind, loc, "same" if same else "diff")] += 1
    print(f"{lab:13s} n={len(E)} succ={sum(e['ok'] for e in E) / len(E):.3f} | " + " | ".join(row))
    print("   failed tasks:", ", ".join(f"{k[0]}/{k[1]}/{k[2]}={n}" for k, n in sorted(C.items(), key=lambda x: -x[1])))
