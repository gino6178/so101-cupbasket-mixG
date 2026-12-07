"""dims_patch.py <repo/sim/mj/scene.py> <repo/sim/mj/run.py> <bimanual/wx_run.sh>: vessel / basket sizes by env on the
planner (MuJoCo) side, with the SAME names the Isaac side already reads, so both stay in step (12/6, real sizes).
  BITIDY_CB_CUP_RTOP / _RBOT / _H, BITIDY_CB_BOWL_RTOP / _RBOT / _H, BITIDY_CB_IN_L / _IN_W / _WALL_H   (m)
  MJ_ZONE_CUP / MJ_ZONE_BOWL   zone centres along the basket (run.py; defaults -0.047 / 0.032)
wx_run.sh (v4rec): BITIDY_CB_IN_L / IN_W keep 0.18 / 0.12 unless given. Idempotent; originals -> .bak_dims."""
import shutil, sys
def patch(p, edits, mark):
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print(p, "already patched"); return
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in edits:
        old, new = old.replace("\n", nl), new.replace("\n", nl)
        assert s.count(old) == 1, (p, old[:70], s.count(old)); s = s.replace(old, new)
    shutil.copyfile(p, p + ".bak_dims"); open(p, "w", encoding="utf-8", newline="").write(s); print(p, "patched")
patch(sys.argv[1], [
    ('CUP = geo(0.025, 0.018, 0.055, mass=float(os.environ.get("MJ_CUP_MASS", 0.008)))',
     '_e = lambda n_, d_: float(os.environ.get(n_, d_))  # nvcomp-dims: sizes by env (same names as the Isaac side)\n'
     'CUP = geo(_e("BITIDY_CB_CUP_RTOP", 0.025), _e("BITIDY_CB_CUP_RBOT", 0.018), _e("BITIDY_CB_CUP_H", 0.055), mass=float(os.environ.get("MJ_CUP_MASS", 0.008)))'),
    ('BOWL = geo(0.040, 0.0225, 0.035, mass=0.010)', 'BOWL = geo(_e("BITIDY_CB_BOWL_RTOP", 0.040), _e("BITIDY_CB_BOWL_RBOT", 0.0225), _e("BITIDY_CB_BOWL_H", 0.035), mass=0.010)'),
    ('IN_L, IN_W, B_WALL, B_WALL_H, B_FLOOR = 0.18, 0.12, 0.003, 0.03, 0.003', 'IN_L, IN_W, B_WALL, B_WALL_H, B_FLOOR = _e("BITIDY_CB_IN_L", 0.18), _e("BITIDY_CB_IN_W", 0.12), 0.003, _e("BITIDY_CB_WALL_H", 0.03), 0.003'),
], "nvcomp-dims")
patch(sys.argv[2], [
    ('        u = -0.047 if typ == 0 else 0.032  # cb3_geo.env ZONE_CUP / ZONE_BOWL',
     '        u = float(os.environ.get("MJ_ZONE_CUP", -0.047)) if typ == 0 else float(os.environ.get("MJ_ZONE_BOWL", 0.032))  # nvcomp-dims (cb3_geo.env ZONE_CUP / ZONE_BOWL)'),
], "nvcomp-dims")
patch(sys.argv[3], [
    ("BITIDY_CB_IN_L=0.18 BITIDY_CB_IN_W=0.12 ", "BITIDY_CB_IN_L=${BITIDY_CB_IN_L:-0.18} BITIDY_CB_IN_W=${BITIDY_CB_IN_W:-0.12} BITIDY_CB_DIMS_PATCH=nvcomp-dims "),
], "nvcomp-dims")
print("DIMS_PATCH_OK")
