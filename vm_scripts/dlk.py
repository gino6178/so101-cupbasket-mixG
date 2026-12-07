"""dlk.py <label>=<tag>[+tag]...: two-arm episodes: how many arms failed (0/1/2), mean t, and per-layout fail overlap."""
import json, sys
def load(t):
    try: return [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    except FileNotFoundError: return []
for spec in sys.argv[1:]:
    lab, tags = spec.split("=", 1); E = [e for t in tags.split("+") for e in load(t)]
    E = [e for e in E if all(e["arms"][a]["tasks"] for a in "LR")]
    c = [0, 0, 0]; T = [[], [], []]
    for e in E:
        k = sum(not all(e["arms"][a]["ok"]) for a in "LR"); c[k] += 1; T[k].append(e["t"])
    m = lambda x: sum(x) / max(1, len(x))
    print(f"{lab:8s} n={len(E)} arms_failed 0:{c[0]} 1:{c[1]} 2:{c[2]} | t: {m(T[0]):.1f} {m(T[1]):.1f} {m(T[2]):.1f}")
