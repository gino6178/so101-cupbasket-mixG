import json, re, sys, collections
for tag in sys.argv[1:]:
    line = [l for l in open(f"/home/USER/v4w/repo/runs/mj_{tag}.log") if l.startswith("SUMMARY")][-1]
    F = json.loads(line[8:])["fails"]
    c = collections.Counter()
    for k, v in F.items():
        m = re.search(r"lost=\('(\w+)'", k)
        tl = re.search(r"tilt=([\d.]+)", k)
        c[(k.split("(")[0], m.group(1) if m else "-", "tip" if tl and float(tl.group(1)) > 0.3 else "")] += v
    print(tag, sum(F.values()), sorted(c.items(), key=lambda x: -x[1]))
