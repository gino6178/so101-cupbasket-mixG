"""scatter_patch.py <repo/sim/mj/run.py>: MJ_SCATTER=1 -> every basket at its own random pose instead of the row
(12/6 user: 托盤、杯子、碗都會隨意擺放). MJ_SCATTER_X=lo,hi / MJ_SCATTER_Y=lo,hi centre ranges (desk frame, m),
MJ_SCATTER_YAW=<rad> (+-), MJ_SCATTER_GAP=<m> minimum wall-to-wall gap. Falls back to the row if no layout is found.
Idempotent, inert when unset (same RNG stream); original -> .bak_scatter."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-scatter" in s:
    print("already patched"); raise SystemExit
nl = "\r\n" if "\r\n" in s else "\n"
A = 'ROW_PERM = os.environ.get("MJ_ROW_PERM", "0") == "1"'
B = "        for j, (x, y, yaw) in enumerate(self.baskets):\n            m.body_pos[ids.basket[j]] = [x, y, 0]\n"
E = [(A, A + '''
SCATTER = os.environ.get("MJ_SCATTER", "0") == "1"  # nvcomp-scatter
_sp = lambda n_, d_: [float(_v) for _v in os.environ.get(n_, d_).split(",")]
SC_X, SC_Y, SC_YAW, SC_GAP = _sp("MJ_SCATTER_X", "0.11,0.23"), _sp("MJ_SCATTER_Y", "-0.22,0.36"), _sp("MJ_SCATTER_YAW", "0.6")[0], _sp("MJ_SCATTER_GAP", "0.02")[0]'''),
     (B, '''        if SCATTER and not self.rack:  # nvcomp-scatter: every basket at its own random pose
            for _ in range(2000):
                bs_ = [(float(rng.uniform(SC_X[0], SC_X[1])), float(rng.uniform(SC_Y[0], SC_Y[1])), float(rng.uniform(-SC_YAW, SC_YAW))) for _k in range(3)]
                if all(_basket_gap(bs_[a], bs_[b]) >= SC_GAP for a in range(3) for b in range(a + 1, 3)):
                    self.baskets = bs_
                    break
''' + B)]
for old, new in E:
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    assert s.count(old) == 1, (old[:60], s.count(old)); s = s.replace(old, new)
shutil.copyfile(p, p + ".bak_scatter"); open(p, "w", encoding="utf-8", newline="").write(s); print("SCATTER_PATCH_OK")
