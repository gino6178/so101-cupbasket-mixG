import json, sys, os, numpy as np
tags = sys.argv[1:]
D = {}
for t in tags:
    f = os.path.expanduser(f"~/v4w/wx/v4res_{t}/episodes.jsonl")
    if not os.path.exists(f):
        print(t, "no file"); continue
    E = [json.loads(l) for l in open(f) if l.strip()]
    D[t] = {e["r"]: e for e in E if e["k"] == 0}
    print(f"{t}: {len(E)} eps, first-episode envs {len(D[t])}")
common = set.intersection(*[set(v) for v in D.values()]) if D else set()
print(f"matched envs: {len(common)}")
print(f"{'tag':10s} {'succ':>6s} {'task':>6s} {'t_ok':>6s} {'t_med':>6s} {'contact':>7s} {'near2':>6s} {'both':>6s} {'par':>6s} {'rate':>5s}")
for t, d in D.items():
    e = [d[r] for r in sorted(common)]
    ok = np.array([x["ok"] for x in e]); tt = np.array([x["t"] for x in e]); mc = np.array([x["minclr"] for x in e])
    print(f"{t:10s} {ok.mean():6.3f} {sum(x['n_ok'] for x in e)/max(sum(x['n_t'] for x in e),1):6.3f} {tt[ok].mean():6.1f} {np.median(tt[ok]):6.1f} "
          f"{(mc<0).mean():7.3f} {(mc<0.02).mean():6.3f} {np.mean([x['both'] for x in e]):6.3f} {np.mean([x['par'] for x in e]):6.3f} {np.mean([x['rate'] for x in e]):5.2f}")
