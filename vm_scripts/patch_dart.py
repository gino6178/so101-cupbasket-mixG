# patch_dart.py <oracle path>: nvcomp 11/27 DART (Laskey et al. CoRL 2017) noise injection for teacher recording.
# V4_DART=<sigma rad> adds temporally correlated (OU, tau V4_DART_TAU s) noise to the EXECUTED arm joint targets of a
# moving arm; the recorded action stays the clean teacher command (arm.q_cmd), so the data shows the teacher pulling the
# arm back from student-like deviations. V4_DART_P = fraction of episodes (rows re-drawn per episode) that get noise.
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8", newline="").read()
old = """                q_t = arm.q_cmd - DQ  # Isaac joints
                ff = """
new = """                q_t = arm.q_cmd - DQ  # Isaac joints
                if DART_S > 0 and arm.plan is not None and getattr(ep, "_dart_on", None) is not False:
                    if getattr(ep, "_dart_on", None) is None:
                        ep._dart_on = bool(np.random.random() < DART_P)
                    if ep._dart_on:
                        nz = getattr(ep, "_dart_n", None)
                        if nz is None:
                            nz = ep._dart_n = np.zeros((2, 5))
                        k_ = math.exp(-CTRL_DT / DART_TAU)
                        nz[a] = k_ * nz[a] + math.sqrt(1 - k_ * k_) * np.random.normal(0.0, DART_S, 5)
                        q_t = q_t + nz[a]
                ff = """
anchor = 'DAGGER = os.environ.get("V4_DAGGER", "0") == "1"'
defs = anchor + """
DART_S = float(os.environ.get("V4_DART", "0"))  # nvcomp 11/27: DART noise sigma (rad) on executed teacher joint targets
DART_TAU = float(os.environ.get("V4_DART_TAU", "0.5"))  # s correlation time of the DART noise
DART_P = float(os.environ.get("V4_DART_P", "1.0"))  # fraction of episodes with DART noise"""
if "DART_S =" in s: print("already"); sys.exit()
assert s.count(old) == 1 and s.count(anchor) == 1, "anchor missing"
s = s.replace(old, new).replace(anchor, defs)
open(p, "w", encoding="utf-8", newline="").write(s); print("patched")
