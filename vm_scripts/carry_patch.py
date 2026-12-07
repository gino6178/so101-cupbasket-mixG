"""carry_patch.py <run.py>: carry higher over a basket that already holds a tall vessel. Idempotent; inert unless
MJ_CARRY_CLEAR > 0.

12/3 (release traces, knock.py): the carry height is max(z_place, basket wall) + 45 mm = bottom at 75 mm nominal, 58-70 mm
with the Isaac arm sag; a cup standing in the basket reaches 59 mm. Bringing a bowl (cup+bowl same basket) or a second cup
to the free zone of that basket clipped the standing cup's rim during carry / align / lower and knocked it over: 5 of 96
cup+bowl scenes, 3 of 76 cup+cup scenes with MJ_CUP_BESIDE (the nested cup stack already carries 15 mm higher).
MJ_CARRY_CLEAR=<m>: the carried bottom stays at least that far above the top of every other vessel resting in the
destination basket.
"""
import sys

p = sys.argv[1]
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
MARK = "# nvcomp-carryclear"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('EP_T = 60.0\n',
     '''# nvcomp-carryclear (12/3): MJ_CARRY_CLEAR=<m> -> the carried bottom stays this far above the top of every vessel that
# rests in the destination basket (carry_patch.py); 0 = off
CARRY_CLEAR = float(os.environ.get("MJ_CARRY_CLEAR", 0.0))
EP_T = 60.0
'''),
    ('''    def dest(self, i, j):
        """(axis xy, bottom z of the placed vessel, carry bottom z) for vessel i into basket j (or the rack)."""
''',
     '''    def dest(self, i, j):
        """(axis xy, bottom z of the placed vessel, carry bottom z) for vessel i into basket j (or the rack)."""
        axis, z, zc = self._dest0(i, j)
        if CARRY_CLEAR > 0 and not (self.rack and S.OBJ_TYPE[i] == 0):  # nvcomp-carryclear
            bx, by, byaw = self.baskets[j]
            cc_, ss_ = math.cos(byaw), math.sin(byaw)
            for o in range(6):
                if o == i:
                    continue
                c, q = self.vessel(o)
                u_, v_ = cc_ * (c[0] - bx) + ss_ * (c[1] - by), -ss_ * (c[0] - bx) + cc_ * (c[1] - by)
                if abs(u_) < S.IN_L / 2 + 0.02 and abs(v_) < S.IN_W / 2 + 0.02 and c[2] < 0.06 and tilt_of(q) < 0.5:
                    zc = max(zc, float(c[2]) + S.GEO[S.OBJ_TYPE[o]]["h"] + CARRY_CLEAR)
        return axis, z, zc

    def _dest0(self, i, j):
'''),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_carry", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("CARRY_PATCH_OK")
