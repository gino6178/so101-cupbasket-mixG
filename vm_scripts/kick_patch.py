"""kick_patch.py <run.py>: release-kick compensation for open-loop stack releases (bowl onto bowl). Idempotent; inert
unless MJ_STACK_KICK is set.

12/3 finding (Isaac release traces, 36 bowl-on-bowl releases of the v9 teacher): the bowl is on the lower bowl's axis
when the jaws start to open (1-4 mm), but while they open it swings on the fixed jaw and lands 10.6 +- 1.9 mm closer to
the gripper tip (and 3.8 +- 3.5 mm to the side). A cone in a cone does not self-centre with mu 1.2: it stays wedged,
tilted 0.033 rad per mm of offset, so 10 mm = 0.33 = the `placed` limit (0.35) -> teacher bowl+bowl .79-.81.
MJ_STACK_KICK=<radial>,<tangential> (m): aim the held bottom that far beyond the axis (radial = horizontal direction
from the tip to the vessel bottom, tangential = 90 deg left of it) so that it lands on the axis.
"""
import sys

p = sys.argv[1]
raw = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in raw
s = raw.replace("\r", "")
MARK = "# nvcomp-stackkick"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('PLACE_UP = float(os.environ.get("MJ_PLACE_UP", 0.008 if S.PRB else 0.003))',
     '''# nvcomp-stackkick (12/3): MJ_STACK_KICK=radial,tangential (m) - an open-loop stack release (bowl onto bowl) is aimed
# this far beyond the lower vessel's axis, because the vessel swings back toward the tip while the jaws open (kick_patch.py)
STACK_KICK = tuple(float(v) for v in os.environ["MJ_STACK_KICK"].split(",")) if os.environ.get("MJ_STACK_KICK") else None
# MJ_REL_COMP="cf:r,t/bf:r,t/bs:r,t" (m): the same compensation per release kind - c/b = cup/bowl, f/s = onto the basket
# floor / onto a vessel (open-loop releases only; the closed-loop cup stack is not touched). bs defaults to MJ_STACK_KICK.
REL_COMP = {kv.split(":")[0]: tuple(float(v) for v in kv.split(":")[1].split(",")) for kv in os.environ.get("MJ_REL_COMP", "").replace(";", "/").split("/") if ":" in kv}
if STACK_KICK is not None:
    REL_COMP.setdefault("bs", STACK_KICK)
# MJ_STACK_UP_BOWL (m): release height of a bowl over its nested position, on top of PLACE_UP (default = MJ_STACK_UP). The
# swing grows with the drop (floor release: 5 mm drop -> 4 mm swing; stack: 15 mm -> 10 mm), so a lower release lands truer.
STACK_UP_BOWL = float(os.environ.get("MJ_STACK_UP_BOWL", os.environ.get("MJ_STACK_UP", 0.022 if S.PRB else 0.0)))
# Closed-loop bowl stack (MJ_TRIM_TG_MAX >= 0.015 lets bowls use the hover servo of the cups): the servo target is the
# live lower-bowl axis + the bs compensation; trigger / open-check tolerances for a compensated vessel:
TRIM_TOL_KC = float(os.environ.get("MJ_TRIM_TOL_KC", 0.003))
TRIM_TIN_KC = float(os.environ.get("MJ_TRIM_TIN_KC", 0.005))
PLACE_UP = float(os.environ.get("MJ_PLACE_UP", 0.008 if S.PRB else 0.003))'''),
    ('''            R = Rv_d @ R_gv.T
            # basket / stack: let go just above the support (no pressing down)
            return np.r_[axis, z_carry] - R @ p_gv, R, np.r_[axis, z_place + PLACE_UP + stack_up] - R @ p_gv
''',
     '''            R = Rv_d @ R_gv.T
            ax_ = axis
            kc_ = REL_COMP.get(("c" if S.OBJ_TYPE[i] == 0 else "b") + ("s" if z_place > 0.006 else "f"))
            if kc_ is not None:  # nvcomp-stackkick
                h_ = (R @ p_gv)[:2]
                n_ = float(np.linalg.norm(h_))
                if n_ > 1e-4:
                    h_ = h_ / n_
                    ax_ = np.array(axis[:2], float) + kc_[0] * h_ + kc_[1] * np.array([-h_[1], h_[0]])
            # basket / stack: let go just above the support (no pressing down)
            return np.r_[ax_, z_carry] - R @ p_gv, R, np.r_[ax_, z_place + PLACE_UP + stack_up] - R @ p_gv
'''),
    ('''        stack_up = STACK_UP if (z_place > 0.006 and not (ep.rack and S.OBJ_TYPE[i] == 0)) else 0.0
''',
     '''        stack_up = (STACK_UP_BOWL if S.OBJ_TYPE[i] == 1 else STACK_UP) if (z_place > 0.006 and not (ep.rack and S.OBJ_TYPE[i] == 0)) else 0.0  # nvcomp-stackkick
'''),
    ('''                         "up": 0, "d": np.zeros(3), "xs": None, "sup": None, "gr": float(g_["rim"])}
''',
     '''                         "up": 0, "d": np.zeros(3), "xs": None, "sup": None, "gr": float(g_["rim"])}
            self._aim["kc"] = REL_COMP.get(("c" if S.OBJ_TYPE[i] == 0 else "b") + "s")  # nvcomp-stackkick
            if self._aim["kc"] is not None:
                self._aim["tol"], self._aim["tin"] = TRIM_TOL_KC, TRIM_TIN_KC
'''),
    ('''            cxy = np.array(cv[:2], float)
            ev = cxy - am["axis"]
''',
     '''            cxy = np.array(cv[:2], float)
            ev = cxy - am["axis"]
            if am.get("kc") is not None:  # nvcomp-stackkick: servo to the point from which the release swing ends on the axis
                h_ = cxy - self.kin.fk(xa)[0][:2]
                n_ = float(np.linalg.norm(h_))
                if n_ > 1e-4:
                    h_ = h_ / n_
                    ev = ev - (am["kc"][0] * h_ + am["kc"][1] * np.array([-h_[1], h_[0]]))
'''),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_kick", "w", encoding="utf-8", newline="").write(raw)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("KICK_PATCH_OK")
