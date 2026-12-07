"""dgfail_patch.py <bimanual dir>: failure-state DAgger takeover (12/3). Idempotent; needs evt_patch.py (nvcomp-dgevt)
applied first; inert unless V4_DG_FAIL is set.

  V4_DG_FAIL=<lo>,<hi>   (s) with V4_DAGGER=1: the oracle takes over when the POLICY has left a commanded, not yet placed
                         vessel resting in a bad state for t ~ U(lo, hi) s: nobody holds it (every tip > 12 cm away), it
                         does not move, and it is tilted > 0.35 / perched (bottom > 2 cm up) / more than 3 cm away from
                         where it started (dropped or knocked).  -> oracle labels for "pick it up again and place it".
  V4_DG_STALL=<lo>,<hi>  (s, default 3,6): ... or when the policy holds a vessel in the air (bottom > 5 cm up, a tip within
                         8 cm) without moving it for t ~ U(lo, hi) s.  -> labels for the frozen-in-the-air states.
  Works together with V4_DG_EVT (stack-approach trigger): whichever fires first. With V4_DG_FAIL alone there is no random
  takeover time; episodes without any trigger end at V4_POL_T and are not recorded.
Why: the DAgger rounds took over at a random time U(2,30) s, mostly before the student had made its mistake, and the
teacher never re-placed a badly released vessel (see replace_patch.py), so the data had no recovery from the student's
own failure states (12/2 audit: failed tasks end tipped / perched at the basket, held in the air, or left on the table).
"""
import os
import sys

bim = sys.argv[1]
MARK = "# nvcomp-dgfail"
p = os.path.join(bim, "oracle_cup_basket_v4.py")
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
if "# nvcomp-dgevt" not in s:
    raise SystemExit("apply evt_patch.py first")
EDITS = [
    ('DG_EVT_R = tuple(float(v) for v in os.environ.get("V4_DG_EVT_R", "0.06,0.06").split(","))  # m, U(lo, hi) per episode\n',
     '''DG_EVT_R = tuple(float(v) for v in os.environ.get("V4_DG_EVT_R", "0.06,0.06").split(","))  # m, U(lo, hi) per episode
# nvcomp-dgfail (12/3): V4_DG_FAIL=lo,hi (s) -> takeover when the policy left a commanded vessel resting in a bad state
# (tilted / perched / dropped) for U(lo, hi) s, or (V4_DG_STALL) holds one in the air without moving (dgfail_patch.py)
DG_FAIL = tuple(float(v) for v in os.environ["V4_DG_FAIL"].split(",")) if os.environ.get("V4_DG_FAIL") else None
DG_STALL = tuple(float(v) for v in os.environ.get("V4_DG_STALL", "3,6").split(","))
'''),
    ('''            self.h_evt = float(rg_.uniform(*DG_EVT)) / 1000.0
            self.r_evt = float(rg_.uniform(*DG_EVT_R))
''',
     '''            self.h_evt = float(rg_.uniform(*DG_EVT)) / 1000.0
            self.r_evt = float(rg_.uniform(*DG_EVT_R))
        self._fs = {}
        if DAGGER and DG_FAIL:  # nvcomp-dgfail
            self.t_sw = 1e9
            rg_ = np.random.default_rng(int(script.seed) * 100043 + idx)
            self.t_rest, self.t_stall = float(rg_.uniform(*DG_FAIL)), float(rg_.uniform(*DG_STALL))

    def _dg_fail(self):
        """nvcomp-dgfail: a commanded vessel rests in a bad state, or is held in the air without moving."""
        if not DG_FAIL:
            return False
        hit = None
        for i, j in self.pairs:
            c, q = self.vessel(i)
            st = self._fs.setdefault(i, {"p": np.array(c, float), "still": 0.0})
            mv = float(np.linalg.norm(c - st["p"]))
            st["p"] = np.array(c, float)
            st["still"] = st["still"] + CTRL_DT if mv < 0.0003 else 0.0  # < 0.3 mm per control step (~9 mm/s)
            if hit is not None or self.placed(i, j):
                continue
            near = min(float(np.linalg.norm(self.kin[s_].fk(self.arm_x(s_))[0] - c)) for s_ in SIDES)
            tilt = float(tilt_of(q))
            moved = float(np.linalg.norm(c[:2] - np.array(self.start[i][:2], float)))
            if near > 0.12 and st["still"] >= self.t_rest and (tilt > 0.35 or c[2] > 0.02 or moved > 0.03):
                kind = "rest"
            elif c[2] > 0.05 and near < 0.08 and st["still"] >= self.t_stall:
                kind = "stall"
            else:
                continue
            hit = {"kind": kind, "obj": int(i), "tilt": round(tilt, 3), "z_mm": round(1000 * float(c[2]), 1), "moved_mm": round(1000 * moved, 1),
                   "near_mm": round(1000 * near, 1), "still_s": round(st["still"], 2)}
        if hit is None:
            return False
        self._evt = hit
        return True
'''),
    ('''        if DG_EVT:  # nvcomp-dgevt: the time limit of the oracle part counts from here
''',
     '''        if DG_EVT or DG_FAIL:  # nvcomp-dgevt: the time limit of the oracle part counts from here
'''),
    ('            elif DAGGER and self.t_success is None and (self.t >= self.t_sw or self._dg_evt()):\n',
     '            elif DAGGER and self.t_success is None and (self.t >= self.t_sw or self._dg_evt() or self._dg_fail()):\n'),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_dgfail", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("DGFAIL_PATCH_OK")
