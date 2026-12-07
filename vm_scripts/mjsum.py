import json, sys, os, numpy as np
for tag in sys.argv[1:]:
    f = os.path.expanduser(f"~/v4w/repo/runs/mj/{tag}/summary.json")
    if not os.path.exists(f): print(tag, "missing"); continue
    E = json.load(open(f))["episodes"]
    ok = np.array([e["ok"] for e in E]); t = np.array([e["t"] for e in E])
    con = np.array([e["aa"]["contact_steps"] > 0 for e in E]); gd = np.array([e["aa"]["min_grip_d"] for e in E])
    ntask = np.array([sum(len(v["ok"]) for v in e["arms"].values()) for e in E])
    split = np.array([all(len(v["ok"]) > 0 for v in e["arms"].values()) for e in E])
    to = np.array([e["t"] >= 59.9 for e in E])
    bm = np.array([e["aa"].get("both_mv", 0) / 30 for e in E]); am = np.array([e["aa"].get("any_mv", 0) / 30 for e in E])
    ntk = np.maximum(ntask, 1)
    stp = np.array([e["aa"].get("stops", 0) for e in E]) / ntk; stl = np.array([e["aa"].get("still_work", 0) / 30 for e in E]) / ntk
    co = {}
    for e in E:
        for k, v in (e.get("coord") or {}).items(): co[k] = co.get(k, 0) + v
    print(f"{tag:10s} n={len(E)} succ={ok.mean():.3f} t_ok={t[ok].mean():.1f} med={np.median(t[ok]):.1f} split_t={t[ok & split].mean():.1f} "
          f"both_mv={bm[split].mean():.1f}s/{am[split].mean():.1f}s stops/task={stp.mean():.1f} still/task={stl.mean():.1f}s contact={con.mean():.3f} timeout={to.sum()} grip_d_min={gd.min():.3f} coord={ {k: round(v / len(E), 2) for k, v in co.items()} }")
