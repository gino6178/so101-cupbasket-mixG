"""evsplit.py <label>=<tag>[+<tag>...] ...: pooled results split into single-arm (only one arm moves) / two-arm (both arms move)."""
import json, sys, numpy as np
def load(t):
    try: return [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    except FileNotFoundError: return []
print(f"{'model':14s} | {'single-arm: n succ t_ok(med) contact':40s} | {'two-arm: n succ t_ok(med) contact':40s} | all: n succ")
for spec in sys.argv[1:]:
    lab, tags = spec.split("=", 1); E = [e for t in tags.split("+") for e in load(t)]
    if not E: print(lab, "none"); continue
    out = []
    for two in (False, True):
        S = [e for e in E if (sum(len(v["tasks"]) > 0 for v in e["arms"].values()) == 2) == two]
        if not S: out.append(f"{'-':40s}"); continue
        ok = np.array([e["ok"] for e in S]); tt = np.array([e["t"] for e in S]); mc = np.array([e.get("mesh", [0, 0])[0] > 0 for e in S])
        out.append(f"n={len(S):3d} succ={ok.mean():.3f} t_ok={tt[ok].mean() if ok.any() else 0:4.1f}({np.median(tt[ok]) if ok.any() else 0:4.1f}) contact={mc.mean():.3f}".ljust(40))
    ok = np.array([e["ok"] for e in E])
    print(f"{lab:14s} | {out[0]} | {out[1]} | n={len(E)} succ={ok.mean():.3f}")
