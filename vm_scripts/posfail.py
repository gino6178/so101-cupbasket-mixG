"""posfail.py <scanpos json> <label>=<tag>[+tag]...: two-arm task success vs object start position along the slide axis."""
import json, sys, numpy as np
P = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
for spec in sys.argv[2:]:
    lab, tags = spec.split("=", 1); rows = []
    for t in tags.split("+"):
        for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl"):
            e = json.loads(l)
            if sum(len(v["tasks"]) > 0 for v in e["arms"].values()) != 2: continue
            p = P[e["ep"]]; base_y = np.mean([q[1] for q in p["pan"]])
            for s, v in e["arms"].items():
                for (i, j), ok in zip(v["tasks"], v["ok"]): rows.append((p["obj"][str(i)][1] - base_y, p["obj"][str(i)][0], ok))
    r = np.array(rows, float); dy = r[:, 0]
    bins = np.percentile(dy, [0, 25, 50, 75, 100])
    s = " | ".join(f"dy[{bins[k]:+.2f},{bins[k+1]:+.2f}] succ={r[(dy >= bins[k]) & (dy <= bins[k+1]), 2].mean():.2f}" for k in range(4))
    print(f"{lab:8s} tasks={len(r)} {s}")
