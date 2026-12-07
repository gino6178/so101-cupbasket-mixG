"""evt_patch.py <bimanual dir>: event-triggered DAgger takeover (12/2). Idempotent; inert unless V4_DG_EVT is set.

  V4_DG_EVT=<lo>,<hi>  (mm) with V4_DAGGER=1: instead of a random takeover time, the oracle takes over the moment the
                       POLICY has carried a vessel over another commanded vessel that already rests in the same basket:
                       lateral distance < r ~ U(V4_DG_EVT_R = lo,hi m; default 0.06,0.06) and the carried vessel's bottom less than h ~ U(lo, hi) mm
                       above the lower one's rim (h drawn per episode). Episodes where that never happens end at
                       V4_POL_T without a takeover and are not recorded.
Why: with V4_DG_T=2,30 the takeover hit the student's stacking approach in ~1% of the nest scenes (the student gets there
at a median of 38 s), so the DAgger rounds had no oracle labels from the student's own misaligned stacking states.
"""
import os
import sys

bim = sys.argv[1]
MARK = "# nvcomp-dgevt"
p = os.path.join(bim, "oracle_cup_basket_v4.py")
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('DG_TMAX = _f("V4_DG_TMAX", 45.0)\n',
     '''DG_TMAX = _f("V4_DG_TMAX", 45.0)
# nvcomp-dgevt (12/2): V4_DG_EVT=lo,hi (mm) -> takeover when the policy holds a vessel within V4_DG_EVT_R of a commanded
# vessel resting in the same basket (r ~ U(V4_DG_EVT_R)), less than h ~ U(lo, hi) mm above its rim (see evt_patch.py)
DG_EVT = tuple(float(v) for v in os.environ["V4_DG_EVT"].split(",")) if os.environ.get("V4_DG_EVT") else None
DG_EVT_R = tuple(float(v) for v in os.environ.get("V4_DG_EVT_R", "0.06,0.06").split(","))  # m, U(lo, hi) per episode
''', 1),
    ('        self.t_sw = float(np.random.default_rng(int(script.seed) * 100003 + idx).uniform(*DG_T)) if DAGGER else 1e9\n',
     '''        self.t_sw = float(np.random.default_rng(int(script.seed) * 100003 + idx).uniform(*DG_T)) if DAGGER else 1e9
        self._evt = None
        if DAGGER and DG_EVT:  # nvcomp-dgevt
            self.t_sw = 1e9
            rg_ = np.random.default_rng(int(script.seed) * 100019 + idx)
            self.h_evt = float(rg_.uniform(*DG_EVT)) / 1000.0
            self.r_evt = float(rg_.uniform(*DG_EVT_R))

    def _dg_evt(self):
        """nvcomp-dgevt: the policy carries a vessel just over a commanded vessel that rests in the same basket."""
        if not DG_EVT:
            return False
        for i, j in self.pairs:
            if self.placed(i, j):
                continue
            c, q = self.vessel(i)
            if c[2] < 0.05:
                continue
            for i2, j2 in self.pairs:
                if i2 == i or j2 != j or not self.placed(i2, j2):
                    continue
                c2, _ = self.vessel(i2)
                exy = float(np.hypot(c[0] - c2[0], c[1] - c2[1]))
                dz = float(c[2] - c2[2] - S.GEO[S.OBJ_TYPE[i2]]["h"] - 0.004)
                if exy < self.r_evt and 0.0 < dz < self.h_evt:
                    self._evt = {"obj": int(i), "low": int(i2), "exy_mm": round(1000 * exy, 1), "dz_mm": round(1000 * dz, 1),
                                 "h_mm": round(1000 * self.h_evt, 1), "r_mm": round(1000 * self.r_evt, 1), "tilt": round(float(tilt_of(q)), 3)}
                    return True
        return False
''', 1),
    ('        self.diag["takeover"] = {"t": round(self.t, 2), "tasks": {s: list(a.tasks) for s, a in new.items()}}\n',
     '''        self.diag["takeover"] = {"t": round(self.t, 2), "tasks": {s: list(a.tasks) for s, a in new.items()}}
        if DG_EVT:  # nvcomp-dgevt: the time limit of the oracle part counts from here
            self.t_sw = self.t
            self.diag["takeover"]["evt"] = self._evt
''', 1),
    ('            elif DAGGER and self.t_success is None and self.t >= self.t_sw:\n',
     '            elif DAGGER and self.t_success is None and (self.t >= self.t_sw or self._dg_evt()):\n', 1),
]
for old, new, cnt in EDITS:
    if s.count(old) != cnt:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want {cnt}):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_dgevt", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("EVT_PATCH_OK")
