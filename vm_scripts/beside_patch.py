"""beside_patch.py <run.py>: OPTION (not the agreed behaviour; the user decided 12/1 to keep nesting) - a second cup into
a basket goes to the basket's free bowl zone instead of being nested into the first cup. Idempotent; inert unless
MJ_CUP_BESIDE=1.

Why it exists (12/3): cup-in-cup needs the bottom within 4.5 mm of the lower cup's axis; the student's aim error there is
~17-20 mm and random (stubias.py), two DAgger rounds did not move it (mixH .23, mixJ .22 on the nest scenes). `placed`
only asks for "upright inside the basket", and the bowl zone centre is 79 mm from the cup zone centre (29 mm between the
rims), so a floor placement there has cm-level tolerance. Falls back to nesting when a bowl rests in that basket or is
commanded into it, or the spot is taken.
"""
import sys

p = sys.argv[1]
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
MARK = "# nvcomp-beside"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('EP_T = 60.0\n',
     '''# nvcomp-beside (12/3): MJ_CUP_BESIDE=1 -> a cup whose zone already holds a cup goes to the free bowl zone of the basket
# instead of into that cup (beside_patch.py). Off by default: nesting is the agreed behaviour.
CUP_BESIDE = os.environ.get("MJ_CUP_BESIDE", "0") == "1"
EP_T = 60.0
'''),
    ('''        axis = self.zone(j, typ)
        z = 0.001 + S.B_FLOOR
        for o in range(6):  # stack on same-type vessels already in the zone
''',
     '''        axis = self.zone(j, typ)
        z = 0.001 + S.B_FLOOR
        if CUP_BESIDE and typ == 0 and not self.rack:  # nvcomp-beside
            taken = any(o != i and S.OBJ_TYPE[o] == 0 and np.linalg.norm(self.vessel(o)[0][:2] - axis) < 0.045
                        and self.vessel(o)[0][2] < 0.06 for o in range(6))
            if taken:
                alt = self.zone(j, 1)
                bowl_due = any(S.OBJ_TYPE[o2] == 1 and j2 == j for o2, j2 in self.pairs)
                busy = any(o != i and np.linalg.norm(self.vessel(o)[0][:2] - alt) < 0.075 and self.vessel(o)[0][2] < 0.06 for o in range(6))
                if not bowl_due and not busy:
                    return alt, z, max(z, S.B_WALL_H) + 0.045
        for o in range(6):  # stack on same-type vessels already in the zone
'''),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_beside", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("BESIDE_PATCH_OK")
