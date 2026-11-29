"""selftest.py: replay 2 sim episodes (3,600 control steps, AEGIS active on ~1,100 of them) through AegisReal and compare
with what the sim AEGIS layer sent, then report the per-step compute time on this computer.

    python selftest.py

Pass: max difference < 1e-4 rad and the QP steps fit in the 33 ms control period (30 Hz).
"""
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aegis_real import AegisReal  # noqa: E402

calls = [json.loads(l) for l in gzip.open(os.path.join(HERE, "test", "sim_calls_r4_r8.jsonl.gz"), "rt")]
calls.sort(key=lambda c: c["r"])  # the log interleaves 2 sim envs; replay each env's steps in order (stable sort)
aeg = AegisReal()
last_ep, diff, ms_qp, ms_all, n_mod = None, [], [], [], 0
for c in calls:
    if c["ep"] != last_ep:  # new episode
        aeg.reset()
        last_ep = c["ep"]
    xL, xR = c["xL"], c["xR"]
    state = np.r_[xL[:5], c["gL"], xR[:5], c["gR"], xL[5], xR[5]]
    n0 = aeg.n_active
    out = aeg.filter(state, np.array(c["a"], np.float32))
    ms_all.append(aeg.last_ms)
    if aeg.n_active > n0:
        ms_qp.append(aeg.last_ms)
    ref = np.array(c["out"], np.float32)
    n_mod += bool(np.abs(ref - np.array(c["a"], np.float32)).max() > 0)
    diff.append(float(np.abs(out - ref).max()))
d = max(diff)
print(f"steps {len(calls)}  sim AEGIS modified {n_mod}  here modified {aeg.n_active}  solver failures {aeg.n_fail}")
print(f"max |here - sim| = {d:.2e} rad")
print(f"ms per step: median {np.median(ms_all):.1f}  p99 {np.percentile(ms_all, 99):.1f}")
print(f"ms per QP step: median {np.median(ms_qp):.1f}  p99 {np.percentile(ms_qp, 99):.1f}  max {max(ms_qp):.1f}")
ok = d < 1e-4 and np.percentile(ms_qp, 99) < 33.0
print("SELFTEST", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
