import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
fs = sorted(glob.glob(sys.argv[1] + "/ep_*.npz"))[:int(sys.argv[2])]
for f in fs:
    z = rl.load(f); m = rl.meta(z)
    if f == fs[0]:
        print("meta keys", sorted(m.keys()))
        for k in ("layout", "baskets", "basket_xy", "starts", "start", "diag", "scene"):
            if k in m: print(k, json.dumps(m[k])[:600])
    b = m.get("baskets") or m.get("layout", {}).get("baskets") if isinstance(m.get("layout"), dict) else m.get("baskets")
    print(os.path.basename(f), m.get("task", "")[:50], "| pairs", [(p.get("object"), p.get("basket"), p.get("obj_xy")) for p in m.get("pairs", [])], "| baskets", b)
