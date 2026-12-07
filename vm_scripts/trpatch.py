# trpatch.py (nvcomp 11/28): V4_TRACE=1 -> per control step trace of policy action (raw, after AEGIS) vs measured state,
# saved per episode to <out>/trace/ep<idx>.npy (diagnose "stuck" arms: blocked vs policy holding vs AEGIS holding).
import shutil, sys, py_compile
p = "/home/USER/v4w/bimanual/oracle_cup_basket_v4.py"
s = open(p).read()
if "V4_TRACE" in s:
    print("ALREADY"); sys.exit(0)
shutil.copy(p, p + ".bak_tr")
a1 = '''            a = c[min(self.k[r], len(c) - 1)]
            if self.aeg is not None:
                a = self.aeg.filter(r, a)
'''
assert s.count(a1) == 1, "a1"
s = s.replace(a1, '''            a = c[min(self.k[r], len(c) - 1)]
            raw_ = np.array(a, np.float32)
            if self.aeg is not None:
                a = self.aeg.filter(r, a)
            if TRACE:
                Sn_ = self.sc.snap
                self.tr.setdefault(r, []).append(np.r_[self.sc.eps[r].t, raw_[:14], np.asarray(a, np.float32)[:14],
                    Sn_["x"]["L"][r][:6], Sn_["grip"]["L"][r], Sn_["x"]["R"][r][:6], Sn_["grip"]["R"][r]].astype(np.float32))
''')
a2 = '''    def finish(self, r, idx, ok):
        fr = self.vid.pop(r, None)
'''
assert s.count(a2) == 1, "a2"
s = s.replace(a2, '''    def finish(self, r, idx, ok):
        tr_ = self.tr.pop(r, None) if TRACE else None
        if tr_:
            os.makedirs(os.path.join(self.sc.out, "trace"), exist_ok=True)
            np.save(os.path.join(self.sc.out, "trace", f"ep{idx:03d}.npy"), np.stack(tr_))
        fr = self.vid.pop(r, None)
''')
a3 = "        self.aeg = None\n        if AEGIS:\n"
assert s.count(a3) == 1, "a3"
s = s.replace(a3, "        self.tr = {}\n" + a3)
a4 = 'AEGIS = os.environ.get("V4_AEGIS", "0") == "1"'
assert s.count(a4) == 1, "a4"
s = s.replace(a4, 'TRACE = os.environ.get("V4_TRACE", "0") == "1"  # nvcomp 11/28: per-step policy/state trace\n' + a4)
open(p, "w").write(s); py_compile.compile(p, doraise=True); print("PATCHED_TR")
