import json, sys, numpy as np
for t in sys.argv[1:]:
    try: E = [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    except FileNotFoundError: print(t, "none"); continue
    out = []
    for n in (1, 2, 3):
        tt = np.array([e["t"] for e in E if e["ok"] and len(e["pairs"]) == n])
        if len(tt): out.append(f"{n}obj n={len(tt)} med={np.median(tt):.1f} p25={np.percentile(tt,25):.1f} p75={np.percentile(tt,75):.1f}")
    print(t, " | ".join(out))
