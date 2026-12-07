import sys, glob, json, numpy as np, collections
C = collections.Counter(); rows = []
for f in sorted(glob.glob(sys.argv[1] + "/**/ep_*.npz", recursive=True)):
    try:
        z = np.load(f, allow_pickle=True); m = json.loads(z["meta"].item()) if "meta" in z else {}
    except Exception as e:
        print("bad", f, e); continue
    tk = (m.get("diag") or {}).get("takeover") or m.get("takeover") or {}
    ev = tk.get("evt") or {}
    kind = ev.get("kind") or ("stack" if "exy_mm" in ev else "none")
    C[kind] += 1; rows.append((kind, tk.get("t"), ev, len(z[z.files[0]])))
print(dict(C))
for r in rows[:int(sys.argv[2]) if len(sys.argv) > 2 else 12]: print(r)
