import json, sys, collections
for t in sys.argv[1:]:
    E = [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    c = collections.Counter()
    for e in E:
        n = len(e["pairs"]); a = sum(len(v["tasks"]) > 0 for v in e["arms"].values())
        c[f"{n}obj_{a}arm"] += 1
    print(t, dict(sorted(c.items())))
