"""dagi_sum.py: pooled success of the 320 fixed-sim eval episodes per model tag + the 93 nest scenes of mixI."""
import json
import os

W = "/home/USER/v4w/wx"
for p in ("v8", "h9", "h9n", "i10", "i10n"):
    E = []
    for t in ("s5", "s6", "s7", "s7b"):
        f = f"{W}/v4rec_{p}_{t}/episodes.jsonl"
        if os.path.exists(f):
            E += [json.loads(l) for l in open(f)]
    if E:
        print(p, "n", len(E), "succ", round(sum(e["ok"] for e in E) / len(E), 3),
              "eject_eps", sum(e.get("ej", [0])[0] > 0 for e in E))
for tag in ("p1", "i1"):
    E = []
    for g in range(4):
        f = f"{W}/v4rec_{tag}_{g}/episodes.jsonl"
        if os.path.exists(f):
            E += [json.loads(l) for l in open(f)]
    if E:
        print("nest93", tag, "n", len(E), "succ", round(sum(e["ok"] for e in E) / len(E), 3))
