"""aegdump_patch.py <aegis_arm.py>: add an env-guarded (V4_AEGIS_DUMP=<dir>) export of the arm models + capsule lists and a
call log (state, policy row, filtered row) for the standalone real-robot AEGIS port. No behaviour change."""
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "V4_AEGIS_DUMP" in s:
    sys.exit("already patched")
A = '        self.n_act = self.n_fail = 0\n'
B = A + '''        self._log = None
        if os.environ.get("V4_AEGIS_DUMP"):
            import json  # noqa: PLC0415
            dd = os.environ["V4_AEGIS_DUMP"]
            os.makedirs(dd, exist_ok=True)
            meta = {}
            for s in ("L", "R"):
                k = self.kin[s]
                m = k.m
                mujoco.mj_saveModel(m, f"{dd}/arm_{s}.mjb", None)
                caps, segs = C._geom(k, s)
                meta[s] = {"qa": [int(v) for v in k.qa], "qs": int(k.qs), "grip_q": int(k.ids.grip_q[s]), "dof": self.dof[s],
                           "jrange": np.asarray(k.ids.jrange[s], float).tolist(), "qpos0": m.qpos0.tolist(),
                           "caps": [[int(g), int(ax), float(hl), float(r)] for g, ax, hl, r in caps],
                           "segs": [[int(g0), int(g1), float(r)] for g0, g1, r in segs]}
            meta.update(slide_max=float(S.SLIDE_MAX), mujoco=mujoco.__version__, D=D, ALPHA=ALPHA, ACT=ACT, NPAIR=NPAIR,
                        MODE=MODE, K_E=K_E, ZW=ZW, DT=DT)
            json.dump(meta, open(f"{dd}/aegis_geom.json", "w"))
            self._log = open(f"{dd}/calls.jsonl", "w")
            self._nlog = 0
'''
C_ = '''        try:
            return self._filter(r, a)
        except Exception as e:  # noqa: BLE001'''
D_ = '''        try:
            out = self._filter(r, a)
            if self._log is not None and self._nlog < 60000:
                import json  # noqa: PLC0415
                Sn = self.sc.snap
                self._log.write(json.dumps({"r": int(r), "ep": id(self.sc.eps[r]),
                                            "xL": [float(v) for v in Sn["x"]["L"][r]], "xR": [float(v) for v in Sn["x"]["R"][r]],
                                            "gL": float(Sn["grip"]["L"][r]), "gR": float(Sn["grip"]["R"][r]),
                                            "a": [float(v) for v in a], "out": [float(v) for v in out]}) + chr(10))
                self._nlog += 1
                if self._nlog % 2000 == 0:
                    self._log.flush()
            return out
        except Exception as e:  # noqa: BLE001'''
for a, b in ((A, B), (C_, D_)):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
