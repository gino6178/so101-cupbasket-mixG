"""pick_trace_patch.py <run.py>: append the pick tracer (env MJ_PICKTRACE=<dir>) to sim/mj/run.py. Idempotent, no
behaviour change. Logs every control step of the pick stage (+1 s after it): vessel pose, measured tip pose, the planned
grasp tip / rotation, jaw command and measured jaw, the vessel in the gripper frame. Why (12/3): the teacher's first bowl
grasp misses in 38 % of the bowl tasks on Isaac (cups 3 %)."""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
CR = chr(13)
CRLF = CR in s
s = s.replace(CR, "")
MARK = "# --- nvcomp pick tracer"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
BLOCK = r'''

# --- nvcomp pick tracer (12/3): MJ_PICKTRACE=<dir> logs every control step of the pick stage (+1 s after it).
_PT_DIR = os.environ.get("MJ_PICKTRACE", "")
if _PT_DIR:
    os.makedirs(_PT_DIR, exist_ok=True)
    _PT_F = open(os.path.join(_PT_DIR, f"pk_{os.getpid()}.jsonl"), "a", buffering=1)
    _pt_step0 = ArmRunner.step

    def _pt_step(self, t):
        st0 = self.stage
        _pt_step0(self, t)
        try:
            ep = self.ep
            if (st0 == "pick" or self.stage == "pick") and self.k < len(self.tasks):
                self._pt_task, self._pt_until = self.tasks[self.k], t + 1.0
            tk = getattr(self, "_pt_task", None)
            if tk is None or t > getattr(self, "_pt_until", -1.0):
                return
            i, j = tk
            c, q = ep.vessel(i)
            x = ep.arm_x(self.s)
            tip, R_ = self.kin.fk(x)
            Rv = np.zeros(9)
            mujoco.mju_quat2Mat(Rv, q)
            Rv = Rv.reshape(3, 3)
            nm = self.plan.at(t - self.t0)[0] if self.plan is not None else "-"
            row = {"ep": int(getattr(ep, "idx", -1)), "s": self.s, "t": round(float(t), 3), "st": self.stage, "st0": st0, "nm": nm, "obj": int(i),
                   "c": [round(float(v), 4) for v in c], "tilt": round(float(tilt_of(q)), 3), "tip": [round(float(v), 4) for v in tip],
                   "pgv": [round(float(v), 4) for v in R_.T @ (c - tip)], "vz_g": [round(float(v), 3) for v in R_.T @ Rv[:, 2]],
                   "gc": round(float(getattr(self, "grip_cmd", float("nan"))), 3), "retries": int(self.retries),
                   "qe": round(float(np.abs(x[:5] - self.q_cmd).max()), 4), "zp": round(float(getattr(self, "z_pick", 0.0)), 4)}
            tg = getattr(self, "tip_grasp", None)
            if tg is not None:
                row["tg"] = [round(float(v), 4) for v in tg]
                Rg = getattr(self, "R_grasp", None)
                if Rg is not None:
                    row["re"] = round(float(np.linalg.norm(P.rot_err(R_, Rg))), 4)
                    row["tg_g"] = [round(float(v), 4) for v in Rg.T @ (tip - tg)]  # measured tip - planned tip, in the planned gripper frame
            sc = getattr(ep, "script", None)
            if sc is not None:
                row["g"] = round(float(sc.snap["grip"][self.s][ep.row]), 3)
            _PT_F.write(json.dumps(row) + "\n")
        except Exception as e_:  # tracing must never break an episode
            _PT_F.write(json.dumps({"err": repr(e_)}) + "\n")

    ArmRunner.step = _pt_step
'''
b = s.index('\nif __name__ == "__main__":')
s = s[:b].rstrip() + "\n" + BLOCK + "\n" + s[b:]
open(p + ".bak_picktrace", "w", encoding="utf-8", newline="").write(open(p, encoding="utf-8", newline="").read())
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", CR + "\n") if CRLF else s)
print("PICKTRACE_PATCH_OK")
