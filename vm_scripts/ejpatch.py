# ejpatch.py (nvcomp 11/28): add a vessel speed-spike detector (sim ejection) to the V4 harness episode result.
import re, shutil, sys
p = "/home/USER/v4w/bimanual/oracle_cup_basket_v4.py"
s = open(p).read()
if "_ej_first" in s:
    print("ALREADY"); sys.exit(0)
shutil.copy(p, p + ".bak_ej")
anchor = "        # finished episodes are judged on THIS step's state (before the new action)\n"
assert s.count(anchor) == 1, "anchor"
block = '''        if CLR_EVERY > 0 and self.steps % CLR_EVERY == 0:  # nvcomp 11/28: vessel speed spikes = sim ejection detector
            for r in range(n):
                ep = self.eps[r]
                if ep is None:
                    continue
                try:
                    P_ = np.array([np.asarray(ep.vessel(i)[0], dtype=float)[:3] for i in range(6)])
                except Exception:  # noqa: BLE001
                    continue
                prev = getattr(ep, "_vprev", None)
                ep._vprev = P_
                if prev is None:
                    continue
                sp = np.linalg.norm(P_ - prev, axis=1) / (CLR_EVERY * CTRL_DT)
                k = int(sp.argmax())
                ep._vmax = max(getattr(ep, "_vmax", 0.0), float(sp[k]))
                if sp[k] > EJ_V:
                    ep._ej = getattr(ep, "_ej", 0) + 1
                    if not hasattr(ep, "_ej_first"):
                        ep._ej_first = [k, round(float(ep.t), 2), round(float(sp[k]), 2), [round(float(x), 3) for x in prev[k]], [round(float(x), 3) for x in P_[k]]]
'''
s = s.replace(anchor, block + anchor)
a2 = '        res["minclr"] = round(float(getattr(self, "_minclr", 9.0)), 4)\n'
assert s.count(a2) == 1, "a2"
s = s.replace(a2, a2 + '        res["vmax"] = round(float(getattr(self, "_vmax", 0.0)), 2)\n        res["ej"] = [getattr(self, "_ej", 0), getattr(self, "_ej_first", None)]\n')
a3 = 'CLR_EVERY = int(_f("V4_CLR_EVERY", 3))'
assert s.count(a3) == 1, "a3"
s = s.replace(a3, 'EJ_V = _f("V4_EJ_V", 1.0)  # nvcomp 11/28: vessel speed [m/s] counted as an ejection spike\n' + a3)
open(p, "w").write(s)
import py_compile; py_compile.compile(p, doraise=True); print("PATCHED")
