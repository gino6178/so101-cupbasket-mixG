"""realpal_patch.py <bimanual dir>: real-cell palette glue (12/6), idempotent, inert unless the env vars are set.
Originals kept as <file>.bak_realpal.

cup_basket_env_cfg.py (BITIDY_CB_PALETTE=paint9 only):
  BITIDY_CB_PAINT_SRGB="name:r/g/b,name:r/g/b"  override / add paints (sRGB 0..1)
  BITIDY_CB_PAINT9_OBJ="p0,..,p5"               paint of cup 0-2 and bowl 3-5
  BITIDY_CB_PAINT9_BASKET="p0,p1,p2"            paint of basket 0-2
vla_record.py: spoken names of the new paint "teal" (the real light-blue basket).
"""
import sys

d = sys.argv[1]
MARK = "# --- nvcomp realpal"


def patch(name, edits):
    p = f"{d}/{name}"
    s = open(p, encoding="utf-8").read()
    if MARK in s:
        print(name, "already patched")
        return
    open(p + ".bak_realpal", "w", encoding="utf-8", newline="\n").write(s)
    for old, new in edits:
        assert s.count(old) == 1, (name, old[:50], s.count(old))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print(name, "patched")


BLOCK = MARK + ''' (12/6): the real cell's colours by env; unset = unchanged
if os.environ.get("BITIDY_CB_PAINT_SRGB"):
    for _kv in os.environ["BITIDY_CB_PAINT_SRGB"].split(","):
        _k, _v = _kv.split(":")
        PAINT_SRGB[_k] = tuple(float(_x) for _x in _v.split("/"))
        assert len(PAINT_SRGB[_k]) == 3, _kv
if os.environ.get("BITIDY_CB_PAINT9_OBJ"):
    PAINT9_OBJ = tuple(os.environ["BITIDY_CB_PAINT9_OBJ"].split(","))
    assert len(PAINT9_OBJ) == 6 and all(_k in PAINT_SRGB for _k in PAINT9_OBJ), PAINT9_OBJ
if os.environ.get("BITIDY_CB_PAINT9_BASKET"):
    PAINT9_BASKET = tuple(os.environ["BITIDY_CB_PAINT9_BASKET"].split(","))
    assert len(PAINT9_BASKET) == 3 and all(_k in PAINT_SRGB for _k in PAINT9_BASKET), PAINT9_BASKET
if PALETTE == "paint9":
'''
NAMES9 = '    OBJ_NAMES = ("red cup", "yellow cup", "blue cup", "pink bowl", "aqua bowl", "royal bowl")\n'
patch("cup_basket_env_cfg.py", [
    ('\nif PALETTE == "paint9":\n', "\n" + BLOCK),
    (NAMES9, NAMES9 + '    if os.environ.get("BITIDY_CB_PAINT9_OBJ"):\n'
                      '        OBJ_NAMES = tuple(f"{_p} {\'cup\' if _i < 3 else \'bowl\'}" for _i, _p in enumerate(PAINT9_OBJ))\n'),
])
patch("vla_record.py", [
    ('"violet": ("violet", "purple"),', '"violet": ("violet", "purple"), "teal": ("sky blue", "light blue"),  ' + MARK + "\n   "),
])
print("REALPAL_PATCH_OK")
