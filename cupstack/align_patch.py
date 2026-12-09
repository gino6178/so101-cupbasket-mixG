"""align_patch.py <bimanual/oracle_cup_basket_v4.py> <sim/mj/run.py>: data for a local "stack aligner" (12/8).

  V4_ALIGN_REC=1  the recorder adds `align` (T, 8): per arm [ex, ey, ez, dz] = offset (m) of the vessel that arm holds
                  from the resting same-type vessel under it, xy expressed in the arm's TIP frame (what its wrist camera
                  sees), dz = bottom height over the lower rim; nan when the arm holds nothing within 4 cm of such a vessel.
  MJ_AIM_E0=r     a closed-loop stack placement starts its hover up to r m off target (uniform in the disc); the hover
                  servo removes it, so the frames cover offsets from r down to 0.
Idempotent; inert when unset. Originals kept as .bak_align."""
import py_compile, shutil, sys
po, pr = sys.argv[1], sys.argv[2]


def patch(p, edits, mark):
    s = open(p, encoding="utf-8").read()
    if mark in s:
        print("ALREADY", p); return
    shutil.copy(p, p + ".bak_align")
    for a, b in edits:
        assert s.count(a) == 1, (p, s.count(a), a[:60])
        s = s.replace(a, b)
    open(p, "w", encoding="utf-8", newline=chr(10)).write(s)
    py_compile.compile(p, doraise=True); print("PATCHED_ALIGN", p)


patch(po, [
    ('DAGGER = os.environ.get("V4_DAGGER", "0") == "1"',
     'ALIGN_REC = os.environ.get("V4_ALIGN_REC", "0") == "1"  # nvcomp-align (12/8): offset labels for a local stack aligner\n'
     'DAGGER = os.environ.get("V4_DAGGER", "0") == "1"'),
    ('    def _takeover(self):\n',
     '''    def _align_label(self, s):
        """nvcomp-align: [ex, ey, ez (tip frame), dz over the lower rim] (m) of the vessel arm s holds over a resting
        vessel of the same type; nan when there is none within 4 cm (xy)."""
        out = np.full(4, np.nan, np.float32)
        try:
            tip, Rt = self.kin[s].fk(self.arm_x(s))
            Rt = np.asarray(Rt, float).reshape(3, 3)
        except Exception:  # noqa: BLE001
            return out
        best = None
        for i, _ in self.pairs:
            c, _q = self.vessel(i)
            if c[2] < 0.03 or np.linalg.norm(np.asarray(tip, float) - (c + np.array([0.0, 0.0, S.GEO[S.OBJ_TYPE[i]]["h"]]))) > 0.08:
                continue
            for o in range(6):
                if o == i or S.OBJ_TYPE[o] != S.OBJ_TYPE[i]:
                    continue
                c2, _q2 = self.vessel(o)
                dxy = np.asarray(c[:2], float) - np.asarray(c2[:2], float)
                if c2[2] < 0.06 and np.linalg.norm(dxy) < 0.04 and (best is None or np.linalg.norm(dxy) < np.linalg.norm(best[0])):
                    best = (dxy, float(c[2] - (c2[2] + S.GEO[S.OBJ_TYPE[o]]["rim"])))
        if best is not None:
            e = Rt.T @ np.r_[best[0], 0.0]
            out[:] = [e[0], e[1], e[2], best[1]]
        return out

    def _takeover(self):
'''),
    ('            b["pert"].append([aL.pert_id, aR.pert_id])\n',
     '            b["pert"].append([aL.pert_id, aR.pert_id])\n'
     '            if ALIGN_REC:\n'
     '                b.setdefault("align", []).append(np.concatenate([ep._align_label("L"), ep._align_label("R")]))\n'),
    ('perturbed=pert, phase=np.array(b["phase"], np.int8), meta=json.dumps(meta))',
     'perturbed=pert, phase=np.array(b["phase"], np.int8), meta=json.dumps(meta),\n'
     '                 **({"align": np.array(b["align"], np.float32)} if b.get("align") else {}))'),
], "nvcomp-align")
patch(pr, [
    ('TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))',
     'AIM_E0 = float(os.environ.get("MJ_AIM_E0", 0.0))  # nvcomp-align (12/8): m, a closed-loop stack hover starts this far off\n'
     'TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))'),
    ('        am.update(xh=np.array(xh, float), xl=np.array(xl, float), tip_h=tip_h, cp=None, th=0.0, trig=False, ochk=False, rel=False, e0=None, to=0.0)\n',
     '        am.update(xh=np.array(xh, float), xl=np.array(xl, float), tip_h=tip_h, cp=None, th=0.0, trig=False, ochk=False, rel=False, e0=None, to=0.0)\n'
     '        if AIM_E0 > 0:  # nvcomp-align: start off target, the hover servo removes it\n'
     '            a_, r_ = np.random.uniform(0.0, 2 * math.pi), AIM_E0 * math.sqrt(np.random.uniform())\n'
     '            am["d"] = np.array([r_ * math.cos(a_), r_ * math.sin(a_), 0.0])\n'),
], "nvcomp-align")
