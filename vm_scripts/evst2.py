import json, sys, numpy as np
for t in sys.argv[1:]:
    try:
        E = [json.loads(l) for l in open(f"/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl")]
    except FileNotFoundError:
        print(t, "none"); continue
    ok = np.array([e["ok"] for e in E]); tt = np.array([e["t"] for e in E])
    mc = np.array([e.get("mesh", [0, 0])[0] for e in E]); pen = np.array([e.get("mesh", [0, 0])[1] for e in E])
    two = np.array([sum(len(v["tasks"]) > 0 for v in e["arms"].values()) == 2 for e in E])
    print(f"{t}: n={len(E)} succ={ok.mean():.3f} t_ok={tt[ok].mean() if ok.any() else 0:.1f} t_all={tt.mean():.1f} "
          f"mesh_contact_eps={(mc > 0).mean():.3f} (pen>2mm {(pen > 2).mean():.3f}, max {pen.max():.1f}mm) "
          f"| two-arm eps {two.sum()}: succ={ok[two].mean() if two.any() else 0:.3f} t_ok={tt[two & ok].mean() if (two & ok).any() else 0:.1f} contact={(mc[two] > 0).mean() if two.any() else 0:.3f}")
