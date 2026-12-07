# best of mixC / mixE / mixF by success over all 320 eval episodes (s5 64 + s6 64 + s7 96 x2)
import json, os
M = {"mixC": "c6", "mixE": "e8", "mixF": "f9", "soupCE": "sp"}
best = None
for m, p in M.items():
    n = k = 0
    for s in ("s5", "s6", "s7", "s7b"):
        f = f"/home/USER/v4w/wx/v4rec_{p}_{s}/episodes.jsonl"
        if not os.path.exists(f): break
        E = [json.loads(l) for l in open(f)]; n += len(E); k += sum(e["ok"] for e in E)
    else:
        print(m, k, n, round(k / n, 3))
        if best is None or k / n > best[1]: best = (m, k / n)
print("BEST", best[0])
