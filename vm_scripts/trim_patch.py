"""trim_patch.py <run.py>: v9 closed-loop stack release (tight-tolerance vessels = cups only) (env MJ_TRIM_TOL > 0; default 0 = unchanged behaviour).
The Isaac drives stick (soft PD + friction, slow integral): natively +-5 mm at the tip, the cup-in-cup tolerance is
4.5 mm. So: hover above the rim of the lower vessel with a gentle integral correction of the tip target running every
step; the moment the held bottom is within the tolerance, plunge (fast lowering, correction still running, no gate);
before the jaws open check that the bottom is inside the mouth, else back up to the hover and try again."""
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read(); CR = chr(13); CRLF = CR in s; s = s.replace(CR, '')
assert "MJ_TRIM_TOL" not in s, "already patched"
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:60])
    s = s.replace(a, b)
# 1. constants
rep('''STACK_UP = float(os.environ.get("MJ_STACK_UP", 0.022 if S.PRB else 0.0))
''', '''STACK_UP = float(os.environ.get("MJ_STACK_UP", 0.022 if S.PRB else 0.0))
# nvcomp 11/30: a cup only drops into the cup below when its bottom is within 4.5 mm of that cup axis (mouth inner
# radius 22.5 mm - bottom radius 18 mm). Isaac traces (93 nest scenes): <= 4.5 mm always nested, > 4.5 mm 38 %; the
# open-loop aim was off by 6.7 mm (median) and the sticky Isaac drives creep / jump by mm while the vessel is lowered.
# MJ_TRIM_TOL > 0: closed-loop stack release (ArmRunner._stack_tail / _trim_back / _apply).
TRIM_TOL = float(os.environ.get("MJ_TRIM_TOL", 0.0))  # m: bottom-to-axis error that triggers the plunge (0 = off)
TRIM_RETRY = int(os.environ.get("MJ_TRIM_RETRY", 3))  # back-ups when the bottom did not go into the mouth
TRIM_HOVER = float(os.environ.get("MJ_TRIM_HOVER", 0.008))  # m: hover with the bottom this far above the lower rim
TRIM_HOLD = float(os.environ.get("MJ_TRIM_HOLD", 0.07))  # s between the trigger and the plunge
TRIM_TMAX = float(os.environ.get("MJ_TRIM_TMAX", 3.0))  # s: longest hover
TRIM_K = float(os.environ.get("MJ_TRIM_K", 1.0))  # 1/s integral gain of the tip correction
TRIM_V = float(os.environ.get("MJ_TRIM_V", 0.008))  # m/s: fastest correction
TRIM_V_GO = float(os.environ.get("MJ_TRIM_V_GO", 0.012))  # m/s: the held vessel may still move this fast at the trigger
TRIM_LOWER_T = float(os.environ.get("MJ_TRIM_LOWER_T", 0.3))  # s: the plunge
TRIM_CARRY_UP = float(os.environ.get("MJ_TRIM_CARRY_UP", 0.015))  # m: a stack placement arrives this much higher (the
# sagging Isaac arm brought the held bottom in < 3 mm over the lower rim in 20 % of the approaches and knocked the vessel)
TRIM_TG_MAX = float(os.environ.get("MJ_TRIM_TG_MAX", 0.008))  # m: closed loop only where the mouth tolerance is tighter than
# this (cups 4.5 mm). Bowls (14.7 mm) keep the open-loop release: 7/7 with it, 4/7 with the closed loop (released tilted).
TRIM_T_IN = float(os.environ.get("MJ_TRIM_T_IN", 0.8))  # s: longest wait at the release pose for the bottom to be in the mouth
''')
# 2. mark the stack placement
rep('''        axis, z_place, z_carry = ep.dest(i, j)
''', '''        axis, z_place, z_carry = ep.dest(i, j)
        self._aim = None
        if (TRIM_TOL > 0 and arrive and z_place > 0.006 and not (ep.rack and S.OBJ_TYPE[i] == 0)
                and S.GEO[S.OBJ_TYPE[i]]["r_in"] - S.GEO[S.OBJ_TYPE[i]]["r_bot"] < TRIM_TG_MAX):
            g_ = S.GEO[S.OBJ_TYPE[i]]
            tg = float(g_["r_in"] - g_["r_bot"])  # how far off the axis the bottom still enters the mouth
            self._aim = {"k": self.k, "i": i, "axis": np.array(axis[:2], float), "z_place": float(z_place),
                         "rim": float(z_place - g_["pitch"] + g_["rim"]), "tol": max(TRIM_TOL, 0.4 * tg), "tin": tg - 0.001,
                         "up": 0, "d": np.zeros(3), "xs": None, "sup": None, "gr": float(g_["rim"])}
            for o_ in range(6):  # the vessel it is stacked on: followed live (it gets nudged by mm while we aim)
                if o_ != i and S.OBJ_TYPE[o_] == S.OBJ_TYPE[i] and np.linalg.norm(self.ep.vessel(o_)[0][:2] - self._aim["axis"]) < 0.002:
                    self._aim["sup"] = o_
            self._trim = {"k": self.k, "n": 0, "e": [], "o": []}
''')
rep('''            if np.linalg.norm(c[:2] - axis) < 0.045:
                axis, z = c[:2].copy(), max(z, c[2] + g["pitch"])
''', '''            if np.linalg.norm(c[:2] - axis) < 0.045 and (TRIM_TOL <= 0 or c[2] < 0.06):  # nvcomp: resting, not carried
                axis, z = c[:2].copy(), max(z, c[2] + g["pitch"])
''')
rep('''        return axis, z, max(z, S.B_WALL_H) + 0.045
''', '''        return axis, z, max(z, S.B_WALL_H) + 0.045 + (TRIM_CARRY_UP if (TRIM_TOL > 0 and z > 0.006 and g["r_in"] - g["r_bot"] < TRIM_TG_MAX) else 0.0)
''')
# 3. hover + tail instead of the plain lowering
rep('''        pl.add("align", T, fn)
''', '''        pl.add("align", T, fn)
        if self._aim is not None:
            am = self._aim
            z_rel = z_place + PLACE_UP + stack_up  # bottom height at the release
            z_hov = max(z_rel, am["rim"] + TRIM_HOVER)
            am["R"], am["dz"], am["above"] = R, float(z_hov - z_rel), bool(z_rel > am["rim"] - 0.003)
            tip_h = tip_l + np.array([0.0, 0.0, am["dz"]])
            T, fn, xh = P.cart_seg(self.kin, xa, tip_c, tip_h, R, P.GRIP_CLOSED, t_min=0.4)
            pl.add("lower", T, fn)
            self._stack_tail(pl, xh, tip_h, t)
            self.stage = "place"
            return
''')
# 4. helpers
rep('''    def _plan_unhook(self, t):
''', '''    def _stack_tail(self, pl, xh, tip_h, t):
        """nvcomp 11/30: hover (servo + trigger in _apply) -> plunge -> open -> free -> up of a closed-loop stack placement."""
        am = self._aim
        R, axis = am["R"], am["axis"]
        tip_h = np.array(tip_h, float)
        tip_l = tip_h - np.array([0.0, 0.0, am["dz"]])
        pl.add("settle", TRIM_HOLD, lambda s, xh=xh: np.r_[xh, P.GRIP_CLOSED])
        T, fn, xl = P.cart_seg(self.kin, xh, tip_h, tip_l, R, P.GRIP_CLOSED, n=4, t_min=TRIM_LOWER_T)
        pl.add("lower", T, fn)
        pl.add("open", OPEN_T, lambda s, xl=xl: np.r_[xl, P.GRIP_CLOSED + (REL_OPEN - P.GRIP_CLOSED) * P.quintic(s)])
        inward = np.r_[axis - tip_l[:2], 0.0]
        inward = inward / max(np.linalg.norm(inward), 1e-6) * 0.010
        T, fn, xf = P.cart_seg(self.kin, xl, tip_l, tip_l + inward, R, REL_OPEN, n=4, t_min=0.3)
        pl.add("free", T, fn)
        self.rel = dict(i=am["i"], z=am["z_place"], tip=tip_l + inward, R=R, axis=axis, tries=0)
        T, fn, xu = P.cart_seg(self.kin, xf, tip_l + inward, tip_l + inward + np.array([0, 0, 0.06]), R, REL_OPEN)
        pl.add("up", T, fn)
        if REL_OPEN < P.GRIP_OPEN:
            pl.add("open2", 0.3, lambda s, xu=xu: np.r_[xu, REL_OPEN + (P.GRIP_OPEN - REL_OPEN) * P.quintic(s)])
        am.update(xh=np.array(xh, float), xl=np.array(xl, float), tip_h=tip_h, cp=None, th=0.0, trig=False, ochk=False, rel=False, e0=None, to=0.0)
        self.plan, self.t0 = pl, t

    def _trim_back(self, t):
        """The bottom is not in the mouth: back up to the hover (the correction keeps running) and trigger again."""
        am = self._aim
        tip0 = am["tip_h"] - np.array([0.0, 0.0, am["dz"]])
        pl = P.Plan()
        T, fn, xh = P.cart_seg(self.kin, am["xl"], tip0, am["tip_h"], am["R"], P.GRIP_CLOSED, n=4, t_min=0.3)
        pl.add("align", T, fn)
        self._stack_tail(pl, xh, am["tip_h"], t)

    def _plan_unhook(self, t):
''')
# 5. servo, trigger, insertion check
rep('''        if self.stage == "place" and name == "up" and getattr(self, "rel", None) and self.rel["tries"] < 2:
            c, _ = self.ep.vessel(self.rel["i"])
            tip_now, _ = self.kin.fk(xa)
            if c[2] > self.rel["z"] + 0.012 and np.linalg.norm(c[:2] - tip_now[:2]) < 0.06:  # hooked on the fixed jaw
''', '''        am = getattr(self, "_aim", None)
        if am is not None and (self.stage != "place" or am["k"] != self.k):
            am = self._aim = None
        if am is not None and name in ("align", "settle", "lower", "open", "free", "up") and "tip_h" in am:
            if am["sup"] is not None and not am["rel"]:
                cs_, qs_ = self.ep.vessel(am["sup"])
                if cs_[2] < 0.06 and tilt_of(qs_) < 0.3:
                    am["axis"], am["rim"] = np.array(cs_[:2], float), float(cs_[2] + am["gr"])
            cv, _ = self.ep.vessel(am["i"])
            cxy = np.array(cv[:2], float)
            ev = cxy - am["axis"]
            ne = float(np.linalg.norm(ev))
            if name in ("settle", "lower") and not am["rel"] and (name == "settle" or am["trig"]):
                vv = float(np.linalg.norm(cxy - am["cp"])) / CTRL_DT if am["cp"] is not None else 9.0
                am["cp"] = cxy
                stp = -TRIM_K * CTRL_DT * (np.r_[ev, cv[2] - (am["rim"] + TRIM_HOVER)] if not am["trig"] else np.r_[ev, 0.0])
                ns = float(np.linalg.norm(stp))
                if ns > TRIM_V * CTRL_DT:
                    stp *= TRIM_V * CTRL_DT / ns
                dn = am["d"] + stp
                nd = float(np.linalg.norm(dn))
                am["d"] = dn if nd < 0.02 else dn * (0.02 / nd)
                am["d"][2] = float(np.clip(am["d"][2], -0.004, 0.014))
                if name == "settle" and not am["trig"]:
                    if am["e0"] is None:
                        am["e0"] = ne
                        self._trim["e"].append(round(ne, 4))
                    am["th"] += CTRL_DT
                    if (ne < am["tol"] and vv < TRIM_V_GO and cv[2] > am["rim"] + 0.003) or am["th"] >= TRIM_TMAX:
                        am["trig"] = True  # plunge now
                        self._trim["e"].append(round(ne, 4))
                        if getattr(self, "_gate_plan", None) is self.plan and hasattr(self, "_gate_done"):
                            # Isaac oracle: no convergence gate before this lowering (the arm must not wait and drift)
                            self._gate_done.update(k_ for k_, sg in enumerate(self.plan.segs) if sg[0] == "lower")
                    else:
                        self.t0 += CTRL_DT  # hover: hold the plan clock
                        self._trim["n"] += 1
            elif name == "open" and not am["ochk"]:
                # at the release pose, before the jaws open: keep correcting; open only with the bottom in the mouth
                stp = -TRIM_K * CTRL_DT * np.r_[ev, 0.0]
                ns = float(np.linalg.norm(stp))
                if ns > TRIM_V * CTRL_DT:
                    stp *= TRIM_V * CTRL_DT / ns
                dn = am["d"] + stp
                nd = float(np.linalg.norm(dn))
                am["d"] = dn if nd < 0.02 else dn * (0.02 / nd)
                if x[6] > P.GRIP_CLOSED + 1e-5:  # the plan clock runs (Isaac: the open gate let go)
                    inside = ne <= am["tin"] + 0.0005 and (am["above"] or cv[2] < am["rim"] + 0.004)
                    am["to"] = am.get("to", 0.0) + CTRL_DT
                    if inside:
                        am["ochk"] = am["rel"] = True
                        self._trim["o"].append(round(ne, 4))
                    elif am["to"] < TRIM_T_IN:
                        self.t0 += CTRL_DT  # not yet: hold the jaws closed
                    elif am["up"] < TRIM_RETRY:
                        am["up"] += 1
                        self._trim["o"].append(round(ne, 4))
                        self._trim_back(t)
                        name, x = self.plan.at(0.0)
                    else:
                        am["ochk"] = am["rel"] = True
                        self._trim["o"].append(round(ne, 4))
            if float(np.linalg.norm(am["d"])) > 1e-5:
                tip_p, R_p = self.kin.fk(np.array(x[:6], float))
                xs, _, _ = self.kin.ik(tip_p + am["d"], R_p, am["xs"] if am["xs"] is not None else np.array(x[:6], float),
                                       q_pref=x[5], w_q=30.0)
                am["xs"] = np.array(xs, float)
                x = np.r_[xs, x[6]]
        if self.stage == "place" and name == "up" and getattr(self, "rel", None) and self.rel["tries"] < 2:
            c, _ = self.ep.vessel(self.rel["i"])
            tip_now, _ = self.kin.fk(xa)
            if am is not None and "tip_h" in am and c[2] > self.rel["z"] + 0.012 and np.linalg.norm(c[:2] - tip_now[:2]) < 0.06:
                self.rel["tip"] = self.rel["tip"] + am["d"]  # the unhook returns to the corrected release point
                self._aim = None
            if c[2] > self.rel["z"] + 0.012 and np.linalg.norm(c[:2] - tip_now[:2]) < 0.06:  # hooked on the fixed jaw
''')
open(p, "w", encoding="utf-8", newline="").write(s.replace(chr(10), CR + chr(10)) if CRLF else s)
print("trim patched", p)
