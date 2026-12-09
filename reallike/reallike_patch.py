"""reallike_patch.py <bimanual/oracle_cup_basket_v4.py>: make the sim behave like the real cell's runner (12/7).

  V4_LAG=lo,hi       the arm joint targets pass a first-order lag before they reach the drives: per episode and per arm
                     joint alpha ~ U(lo, hi) per 30 Hz control step (fit on the real IK demos: 0.12-0.24 = tau 120-260 ms),
                     after a delay of V4_LAG_D=lo,hi whole steps (default 0,1). The plan's velocity feed-forward is off.
                     The recorded action stays the raw command; the state is the (now lagging) measurement, as on the robot.
  V4_POL_LAT=lo,hi   asynchronous policy execution: a query goes out every V4_POL_K steps with that step's observation,
                     its chunk arrives U(lo, hi) control steps later (real: ~150 ms = 4-6), the previous chunk keeps running
                     until then, and the new chunk is entered at the row that matches the elapsed steps (stale rows skipped).
Idempotent; everything is inert when the variables are unset. Original kept as .bak_reallike."""
import py_compile, shutil, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "nvcomp-reallike" in s:
    print("ALREADY"); sys.exit(0)
shutil.copy(p, p + ".bak_reallike")
n = 0


def rep(a, b):
    global s, n
    assert s.count(a) == 1, (s.count(a), a[:70])
    s = s.replace(a, b); n += 1


# ---- knobs
rep('DAGGER = os.environ.get("V4_DAGGER", "0") == "1"',
    '''# nvcomp-reallike (12/7): real servo lag on the arm joint targets + the real runner's asynchronous chunk timing
LAG = tuple(float(v) for v in os.environ["V4_LAG"].split(",")) if os.environ.get("V4_LAG") else None
LAG_D = tuple(int(v) for v in os.environ.get("V4_LAG_D", "0,1").split(","))
POL_LAT = tuple(int(v) for v in os.environ["V4_POL_LAT"].split(",")) if os.environ.get("V4_POL_LAT") else None
DAGGER = os.environ.get("V4_DAGGER", "0") == "1"''')

# ---- lag: after the DART noise, before the feed-forward terms
rep('''                ff = (self.km[a].gravity(x_cmd) / np.maximum(self.kp[a][r], 1e-3)) * self.FF if self.FF else 0.0
''', '''                if LAG is not None:  # nvcomp-reallike: delay + first-order lag of the target, as the real servos
                    lg = getattr(ep, "_lag", None)
                    if lg is None:
                        lg = ep._lag = {"a": np.random.uniform(LAG[0], LAG[1], (2, 5)),
                                        "d": np.random.randint(LAG_D[0], LAG_D[1] + 1, 2), "q": [None, None], "buf": [[], []]}
                    lg["buf"][a].append(np.array(q_t, float))
                    if len(lg["buf"][a]) > int(lg["d"][a]) + 1:
                        lg["buf"][a].pop(0)
                    if lg["q"][a] is None:
                        lg["q"][a] = np.array(self.snap["q_isaac"][s][r], float)
                    lg["q"][a] = lg["q"][a] + lg["a"][a] * (lg["buf"][a][0] - lg["q"][a])
                    q_t = lg["q"][a]
                ff = (self.km[a].gravity(x_cmd) / np.maximum(self.kp[a][r], 1e-3)) * self.FF if self.FF else 0.0
''')
rep("                if self.VFF and arm.plan is not None:  # velocity feed-forward",
    "                if self.VFF and arm.plan is not None and LAG is None:  # velocity feed-forward")

# ---- asynchronous policy execution
rep("        self.chunk, self.k, self.prompt = [None] * n, [0] * n, [\"\"] * n\n",
    "        self.chunk, self.k, self.prompt = [None] * n, [0] * n, [\"\"] * n\n"
    "        self.kq, self.pend = [None] * n, [None] * n  # nvcomp-reallike: steps since the last query / chunk on its way\n")
rep("            self.chunk[r], self.k[r] = None, 0\n            print(f\"V4_POLICY env {r} ep {idx}",
    "            self.chunk[r], self.k[r] = None, 0\n            self.kq[r], self.pend[r] = None, None\n            print(f\"V4_POLICY env {r} ep {idx}")
rep("            need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]\n",
    "            need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]\n"
    "            if POL_LAT is not None:  # nvcomp-reallike: one query every POL_K steps, whatever chunk is running\n"
    "                need = [r for r in rows if self.kq[r] is None or self.kq[r] >= POL_K]\n")
rep("            for j, r in enumerate(need):\n                self.chunk[r], self.k[r] = np.asarray(rep[\"actions\"][j], np.float32), 0\n",
    "            for j, r in enumerate(need):\n"
    "                if POL_LAT is not None and not RL:  # nvcomp-reallike: the chunk arrives later\n"
    "                    self.pend[r] = [np.asarray(rep[\"actions\"][j], np.float32), 0, self.rng.randint(POL_LAT[0], POL_LAT[1])]\n"
    "                    self.kq[r] = 0\n"
    "                    continue\n"
    "                self.chunk[r], self.k[r] = np.asarray(rep[\"actions\"][j], np.float32), 0\n")
rep("        for r in rows:\n            c = self.chunk[r]\n            if c is None:  # V4_RL: fresh episode between two lockstep boundaries -> hold the start pose\n                continue\n",
    "        for r in rows:\n"
    "            if POL_LAT is not None and not RL:  # nvcomp-reallike: switch to the arrived chunk at the matching row\n"
    "                p_ = self.pend[r]\n"
    "                if p_ is not None and p_[1] >= p_[2]:\n"
    "                    self.chunk[r], self.k[r], self.pend[r] = p_[0], p_[1], None\n"
    "                if self.pend[r] is not None:\n"
    "                    self.pend[r][1] += 1\n"
    "                if self.kq[r] is not None:\n"
    "                    self.kq[r] += 1\n"
    "            c = self.chunk[r]\n"
    "            if c is None:  # V4_RL: fresh episode between two lockstep boundaries -> hold the start pose\n"
    "                continue\n")
open(p, "w", encoding="utf-8", newline=chr(10)).write(s)
py_compile.compile(p, doraise=True)
print("PATCHED_REALLIKE", n)
