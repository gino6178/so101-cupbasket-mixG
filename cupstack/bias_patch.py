"""bias_patch.py <bimanual/oracle_cup_basket_v4.py> <sim/mj/run.py>: how far off may a cup be when it is stacked? (12/8)

  MJ_AIM_BIAS=r  (m) the exact-state teacher's closed-loop stack aim is shifted by a FIXED r in a random direction
                 (per placement): it hovers, plunges and opens believing it is on the axis while it is r off - i.e. a
                 student whose alignment has a residual error r. Also logs, per episode, the stack placements
                 (res["stk"] = [cup, r mm]) and every vessel's final pose (res["fin"] = [o, x, y, z, tilt]).
Inert when MJ_AIM_BIAS is unset. Idempotent. Originals kept as .bak_bias."""
import py_compile, shutil, sys
po, pr = sys.argv[1], sys.argv[2]


def patch(p, edits, mark):
    s = open(p, encoding="utf-8").read()
    if mark in s:
        print("ALREADY", p); return
    shutil.copy(p, p + ".bak_bias")
    for a, b in edits:
        assert s.count(a) == 1, (p, s.count(a), a[:60])
        s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline=chr(10)).write(s)
    py_compile.compile(p, doraise=True); print("PATCHED_BIAS", p)


patch(po, [
    ('        res = {"ep": self.idx, "pairs": self.pairs, "t": round(self.t, 2), "arms": {}}\n',
     '        res = {"ep": self.idx, "pairs": self.pairs, "t": round(self.t, 2), "arms": {}}\n'
     '        if os.environ.get("MJ_AIM_BIAS") is not None:  # nvcomp-bias (12/8): stack placements + final poses\n'
     '            res["stk"] = list(getattr(self, "_stk", []))\n'
     '            res["fin"] = [[o_] + [round(float(v_), 4) for v_ in self.vessel(o_)[0]] + [round(float(tilt_of(self.vessel(o_)[1])), 3)] for o_ in range(6)]\n'),
], "nvcomp-bias")
patch(pr, [
    ('TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))',
     'AIM_BIAS = os.environ.get("MJ_AIM_BIAS")  # nvcomp-bias (12/8): m, fixed error of the closed-loop stack aim\n'
     'TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))'),
    ('            self._trim = {"k": self.k, "n": 0, "e": [], "o": []}\n',
     '            self._trim = {"k": self.k, "n": 0, "e": [], "o": []}\n'
     '            if AIM_BIAS is not None:  # nvcomp-bias: the aim is off by a fixed AIM_BIAS in a random direction\n'
     '                a_ = np.random.uniform(0.0, 2 * math.pi)\n'
     '                self._aim["bias"] = float(AIM_BIAS) * np.array([math.cos(a_), math.sin(a_)])\n'
     '                self.ep.__dict__.setdefault("_stk", []).append([int(i), round(float(AIM_BIAS) * 1e3, 1)])\n'),
    ('            ev = cxy - am["axis"]\n',
     '            ev = cxy - am["axis"]\n'
     '            if am.get("bias") is not None:  # nvcomp-bias\n'
     '                ev = ev - am["bias"]\n'),
], "nvcomp-bias")
