"""randlay_patch.py <repo/sim/mj/run.py>: random real-cell layouts (12/6, "實機會隨機擺放").
  MJ_ROW_Y=lo,hi   the basket row centre y is drawn per episode in [lo, hi] (a single value stays fixed, as before)
  MJ_ROW_PERM=1    the three baskets take the row's slots in random order (default: 0 near .. 2 far)
Needs reallay_patch.py. Idempotent, inert when unset (same RNG stream); original -> .bak_randlay."""
import shutil, sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
if "nvcomp-randlay" in s:
    print("already patched"); raise SystemExit
nl = "\r\n" if "\r\n" in s else "\n"
E = [('ROW_Y0 = float(os.environ.get("MJ_ROW_Y", 0.0))',
      'ROW_Y0 = float(os.environ.get("MJ_ROW_Y", "0.0").split(",")[0])\n'
      'ROW_YR = [float(_v) for _v in os.environ.get("MJ_ROW_Y", "").split(",")] if "," in os.environ.get("MJ_ROW_Y", "") else None  # nvcomp-randlay\n'
      'ROW_PERM = os.environ.get("MJ_ROW_PERM", "0") == "1"'),
     ("        row_y = -0.07 if self.rack else ROW_Y0\n",
      "        row_y = -0.07 if self.rack else (float(rng.uniform(ROW_YR[0], ROW_YR[1])) if ROW_YR else ROW_Y0)\n"
      "        slot_ = [int(v) for v in rng.permutation(3)] if ROW_PERM else [0, 1, 2]  # nvcomp-randlay\n"),
     ("                o = (j - 1) * (ROW_PITCH + 0.02)\n", "                o = (slot_[j] - 1) * (ROW_PITCH + 0.02)\n")]
for old, new in E:
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    assert s.count(old) == 1, (old[:60], s.count(old)); s = s.replace(old, new)
shutil.copyfile(p, p + ".bak_randlay"); open(p, "w", encoding="utf-8", newline="").write(s); print("RANDLAY_PATCH_OK")
