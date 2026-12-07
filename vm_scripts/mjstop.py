import json, sys, os, collections
for tag in sys.argv[1:]:
    E = json.load(open(os.path.expanduser(f"~/v4w/repo/runs/mj/{tag}/summary.json")))["episodes"]
    nt = sum(sum(len(v["ok"]) for v in e["arms"].values()) for e in E)
    c, d = collections.Counter(), collections.Counter()
    for e in E:
        for k, v in e["aa"].get("stopseg", {}).items(): c[k] += v
        for k, v in e["aa"].get("stilseg", {}).items(): d[k] += v
    print(tag, "tasks", nt)
    for k, v in c.most_common(14): print(f"   {k:22s} stops/task={v/nt:.2f} still/task={d[k]/30/nt:.2f}s")
