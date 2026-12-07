"""rt_patch.py <run.py>: append the release tracer (env MJ_RELTRACE=<dir>) to sim/mj/run.py. Idempotent."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read(); CR = chr(13); CRLF = CR in s; s = s.replace(CR, '')
if "# --- nvcomp release tracer" in s:
    a = s.index("# --- nvcomp release tracer"); b = s.index('\nif __name__ == "__main__":')
    s = s[:a].rstrip() + "\n\n" + s[b:]
BLOCK = r'''

# --- nvcomp release tracer (11/30): MJ_RELTRACE=<dir> logs every control step of the place stage (+2 s after it):
# held vessel pose, the same-basket partner vessel, measured tip, jaw command / measured jaw. No behaviour change.
_RT_DIR = os.environ.get("MJ_RELTRACE", "")
if _RT_DIR:
    os.makedirs(_RT_DIR, exist_ok=True)
    _RT_F = open(os.path.join(_RT_DIR, f"rt_{os.getpid()}.jsonl"), "a", buffering=1)
    _rt_step0 = ArmRunner.step

    def _rt_step(self, t):
        _rt_step0(self, t)
        try:
            ep = self.ep
            if self.stage == "place" and self.k < len(self.tasks):
                self._rt_task, self._rt_until = self.tasks[self.k], t + 2.0
            tk = getattr(self, "_rt_task", None)
            if tk is None or t > getattr(self, "_rt_until", -1.0):
                return
            i, j = tk
            c, q = ep.vessel(i)
            x = ep.arm_x(self.s)
            tip, _ = self.kin.fk(x)
            nm = self.plan.at(t - self.t0)[0] if self.plan is not None else "-"
            row = {"ep": int(getattr(ep, "idx", -1)), "s": self.s, "t": round(float(t), 3), "st": self.stage, "nm": nm, "obj": int(i), "b": int(j),
                   "c": [round(float(v), 4) for v in c], "tilt": round(float(tilt_of(q)), 3), "tip": [round(float(v), 4) for v in tip],
                   "gc": round(float(getattr(self, "grip_cmd", float("nan"))), 3), "tries": int(self.rel["tries"]) if getattr(self, "rel", None) else -1,
                   "relz": round(float(self.rel["z"]), 4) if getattr(self, "rel", None) else None,
                   "ax": [round(float(v), 4) for v in self.rel["axis"]] if getattr(self, "rel", None) else None}
            tr_ = getattr(self, "_trim", None)
            if tr_ is not None and tr_["k"] == self.k:
                row["trn"], row["tre"], row["tro"] = int(tr_["n"]), list(tr_["e"]), list(tr_.get("o", []))
            sc = getattr(ep, "script", None)
            if sc is not None:
                row["g"] = round(float(sc.snap["grip"][self.s][ep.row]), 3)
            oth = []
            for o, jb in ep.pairs:
                if o != i:
                    co, qo = ep.vessel(o)
                    oth.append([int(o), int(jb)] + [round(float(v), 4) for v in co] + [round(float(tilt_of(qo)), 3)])
            row["oth"] = oth
            _RT_F.write(json.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _RT_F.write(json.dumps({"err": repr(e_)}) + "\n")

    ArmRunner.step = _rt_step
'''
i = s.index('\nif __name__ == "__main__":')
s = s[:i].rstrip() + "\n" + BLOCK + "\n" + s[i:]
open(p, "w", encoding="utf-8", newline="").write(s.replace(chr(10), CR + chr(10)) if CRLF else s)
print("patched", p)
