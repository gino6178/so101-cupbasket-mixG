"""pt_patch.py <oracle_cup_basket_v4.py>: append the policy tracer (env V4_POLTRACE=<dir>) to the Isaac harness. Idempotent."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read(); CR = chr(13); CRLF = CR in s; s = s.replace(CR, '')
MARK = "# --- nvcomp policy tracer"
if MARK in s:
    s = s[:s.index(MARK)].rstrip() + "\n"
BLOCK = r'''

# --- nvcomp policy tracer (12/1): V4_POLTRACE=<dir> logs every control step of V4_POLICY episodes: per arm the measured
# tip, the commanded tip (FK of the policy's joint command), jaw command / measured jaw; every commanded vessel's pose.
# No behaviour change.
_PT_DIR = os.environ.get("V4_POLTRACE", "")
if _PT_DIR:
    import json as _ptj

    os.makedirs(_PT_DIR, exist_ok=True)
    _PT_F = open(os.path.join(_PT_DIR, f"pt_{os.getpid()}.jsonl"), "a", buffering=1)
    _pt_upd0 = PolicyDriver.update

    def _pt_update(self, rows):
        _pt_upd0(self, rows)
        try:
            Sn = self.sc.snap
            for r in rows:
                ep = self.sc.eps[r]
                row = {"ep": int(ep.idx), "t": round(float(ep.t), 3), "k": int(self.k[r])}
                for s_ in ("L", "R"):
                    a = ep.arms[s_]
                    tip, _ = ep.kin[s_].fk(ep.arm_x(s_))
                    tc, _ = ep.kin[s_].fk(np.r_[np.asarray(a.q_cmd, float), float(a.slide_cmd)])
                    row[s_] = {"tip": [round(float(v), 4) for v in tip], "tc": [round(float(v), 4) for v in tc],
                               "gc": round(float(a.grip_cmd), 3), "g": round(float(Sn["grip"][s_][r]), 3)}
                o = []
                for i, j in ep.pairs:
                    c, q = ep.vessel(i)
                    o.append([int(i), int(j)] + [round(float(v), 4) for v in c] + [round(float(tilt_of(q)), 3)])
                row["o"] = o
                _PT_F.write(_ptj.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _PT_F.write(_ptj.dumps({"err": repr(e_)}) + "\n")

    PolicyDriver.update = _pt_update
'''
s = s.rstrip() + "\n" + BLOCK
open(p, "w", encoding="utf-8", newline="").write(s.replace(chr(10), CR + chr(10)) if CRLF else s)
print("patched", p)
