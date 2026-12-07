"""reallay_patch.py <repo/sim/mj/run.py> <bimanual/wx_env.py>: real-cell layout + paint saturation glue (12/6).
Idempotent, inert unless the env vars are set; originals kept byte-identical as <file>.bak_reallay.

run.py (Episode.layout):
  MJ_ROW_Y=<m>        y of the basket row centre (default 0; the real cell: ~0.15)
  MJ_OBJ_NEAR=1       vessels start on the camera side of the row only (y < 0), as on the real cell
  MJ_OBJ_Y=lo,hi      |y| range of the vessel starts (default 0,0.42)
wx_env.py (paint9_reset):
  WX_PAINT_SAT=lo,hi  per-object saturation factor of the paint error (default 0.6,1.1)
"""
import shutil
import sys

MARK = "nvcomp-reallay"


def patch(p, edits):
    s = open(p, encoding="utf-8", newline="").read()
    if MARK in s:
        print(p, "already patched")
        return
    shutil.copyfile(p, p + ".bak_reallay")
    nl = "\r\n" if "\r\n" in s else "\n"
    for old, new in edits:
        old, new = old.replace("\n", nl), new.replace("\n", nl)
        assert s.count(old) == 1, (p, old[:60], s.count(old))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8", newline="").write(s)
    print(p, "patched")


CMD = 'CMD_Y_MAX = float(os.environ.get("MJ_CMD_Y_MAX", 0.42))'
patch(sys.argv[1], [
    (CMD, CMD + '''
# nvcomp-reallay (12/6): the real cell's layout by env (unset = unchanged, same RNG stream)
ROW_Y0 = float(os.environ.get("MJ_ROW_Y", 0.0))
OBJ_NEAR = os.environ.get("MJ_OBJ_NEAR", "0") == "1"
if os.environ.get("MJ_OBJ_Y"):
    OBJ_Y = tuple(float(_v) for _v in os.environ["MJ_OBJ_Y"].split(","))'''),
    ("row_y = -0.07 if self.rack else 0.0", "row_y = -0.07 if self.rack else ROW_Y0"),
    ("y = rng.choice((-1, 1)) * rng.uniform(OBJ_Y[0],", "y = (-1 if OBJ_NEAR else rng.choice((-1, 1))) * rng.uniform(OBJ_Y[0],"),
])
OLD = "    src = jitter_palette(pal.clone(), sat=(0.6, 1.1), hue_deg=8.0) * torch.empty(k, 9, 1, device=dev).uniform_(0.85, 1.12)"
patch(sys.argv[2], [
    (OLD, '    _sat = tuple(float(_v) for _v in os.environ.get("WX_PAINT_SAT", "0.6,1.1").split(","))  # nvcomp-reallay\n'
          + OLD.replace("sat=(0.6, 1.1)", "sat=_sat")),
])
print("REALLAY_PATCH_OK")
