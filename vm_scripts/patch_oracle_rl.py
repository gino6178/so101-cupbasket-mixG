"""Apply the opt-in V4_RL hook to oracle_cup_basket_v4.py (p1 copy only; idempotent).

V4_RL=1 (πRL / RLinf env adapter, rlinf/envs/sim/isaaclab/tasks/v4_cupbasket.py is the TCP "policy server"):
  * lockstep queries: every V4_POL_K control steps ALL active rows are sent in one request (RLinf steps a fixed batch);
    a row whose new episode starts between two boundaries holds its start pose until the next boundary;
  * the request also carries "rows" and "events" = [(row, ep_idx, ok, t)] of the episodes finished since the last one
    (the adapter turns them into the sparse success reward and the done flags).
Usage: python patch_oracle_rl.py <oracle_cup_basket_v4.py>
"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "V4_RL" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


rep('POL_HOLD = _f("V4_POL_HOLD", 1.5)\n',
    'POL_HOLD = _f("V4_POL_HOLD", 1.5)\n'
    '# nvcomp 11/26 πRL (RLinf): lockstep chunk queries + finished-episode events for the RLinf env adapter\n'
    'RL = os.environ.get("V4_RL", "0") == "1"\n')
rep("        self.vid_n = int(_f(\"V4_POLVID\", 0))\n",
    "        self.vid_n = int(_f(\"V4_POLVID\", 0))\n"
    "        self.g, self.events = 0, []  # V4_RL: global control-step counter, finished episodes since the last query\n")
rep("        need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]\n",
    "        if RL:\n"
    "            need = list(rows) if self.g % POL_K == 0 else []\n"
    "            self.g += 1\n"
    "        else:\n"
    "            need = [r for r in rows if self.chunk[r] is None or self.k[r] >= POL_K]\n")
rep("""            rep = self.cli.call({"top": self._jpeg(top[need]), "wrist_left": self._jpeg(x[need, 0]),
                                 "wrist_right": self._jpeg(x[need, 1]), "state": state,
                                 "prompt": [self.prompt[r] for r in need]})
""",
    """            req = {"top": self._jpeg(top[need]), "wrist_left": self._jpeg(x[need, 0]),
                   "wrist_right": self._jpeg(x[need, 1]), "state": state,
                   "prompt": [self.prompt[r] for r in need]}
            if RL:
                req["rows"], req["events"], self.events = list(need), self.events, []
            rep = self.cli.call(req)
""")
rep("""        for r in rows:
            c = self.chunk[r]
            a = c[min(self.k[r], len(c) - 1)]
""",
    """        for r in rows:
            c = self.chunk[r]
            if c is None:  # V4_RL: fresh episode between two lockstep boundaries -> hold the start pose
                continue
            a = c[min(self.k[r], len(c) - 1)]
""")
rep("""        if self.pol is not None and self.pol.vid_n:
            self.pol.finish(r, ep.idx, res["ok"])
""",
    """        if self.pol is not None and self.pol.vid_n:
            self.pol.finish(r, ep.idx, res["ok"])
        if RL and self.pol is not None:
            self.pol.events.append((int(r), int(ep.idx), bool(res["ok"]), float(res["t"])))
""")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
