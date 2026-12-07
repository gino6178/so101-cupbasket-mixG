"""replace_patch.py <run.py>: the teacher re-places a vessel it released badly. Idempotent; inert unless MJ_REPLACE > 0.

12/3: at the end of the place stage the teacher logged not_placed and went on to the next task, so neither the pure
teacher demos nor the DAgger takeovers ever show the recovery "the vessel sits tilted / perched in the basket -> grasp
it again and put it down properly". MJ_REPLACE=<n>: up to n extra pick+place attempts per task when the vessel is not
placed after the release, still near upright enough to grasp (tilt < MJ_REPLACE_TILT, default 1.2 rad: perched on a
rim / wedged tilted, not lying flat) and not flung away (z < 0.12).
"""
import sys

p = sys.argv[1]
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
MARK = "# nvcomp-replace"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('EP_T = 60.0\n',
     '''# nvcomp-replace (12/3): MJ_REPLACE=<n> extra pick+place attempts when the released vessel is not placed (replace_patch.py)
REPLACE = int(os.environ.get("MJ_REPLACE", 0))
REPLACE_TILT = float(os.environ.get("MJ_REPLACE_TILT", 1.2))
EP_T = 60.0
'''),
    ('''                self.fail.append(f"not_placed(u={uu:+.3f},v={vv:+.3f},z={c[2]:.3f},tilt={tilt_of(q):.2f},typ={S.OBJ_TYPE[i]},"
                                 f"lost={self.lost},trk={trk})")
            self.lost = None
            self.k += 1
            self.retries = 0
''',
     '''                self.fail.append(f"not_placed(u={uu:+.3f},v={vv:+.3f},z={c[2]:.3f},tilt={tilt_of(q):.2f},typ={S.OBJ_TYPE[i]},"
                                 f"lost={self.lost},trk={trk})")
                if REPLACE > 0 and getattr(self, "replaces", 0) < REPLACE and tilt_of(q) < REPLACE_TILT and c[2] < 0.12:  # nvcomp-replace
                    self.replaces = getattr(self, "replaces", 0) + 1
                    self.lost = None
                    self.stage = "idle"  # same task again: pick it where it sits now
                    self._plan_open_up(t)
                    return
            self.replaces = 0
            self.lost = None
            self.k += 1
            self.retries = 0
'''),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_replace", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("REPLACE_PATCH_OK")
