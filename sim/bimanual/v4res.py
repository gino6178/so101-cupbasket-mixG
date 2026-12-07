"""V4 + flowcoll: residual PPO on the V4 IK oracle with both arms working at once (no token), arm-arm safety learned.

    isaaclab train ... --task BiTidy-CupBasket-Wrist-SO101 \
        --external_callback isaaclab_tutorial.tasks.bimanual.v4res.install_v4res      (same env vars as wx_run.sh v4rec)

Base: ``oracle_cup_basket_v4.CupBasketScriptV4`` (the colleague's sim/mj planner under Isaac physics) with MJ_TOKEN=0,
so both arms run their task queues at the same time (MuJoCo: median episode 37.8 s -> 31.3 s, but 10.9 % of episodes
have arm-arm contact and success 96.9 % -> 90.6 %). The residual policy (one network, both arms) outputs 12 numbers:
  dims 0-4 / 6-10: joint offsets added to the oracle's arm action (x V4R_JSCALE rad, action scale 1.0);
  dims 5 / 11:     per-arm plan-clock rate = clamp(1 + V4R_RATE * a, 0, 1): < 1 slows / pauses that arm's plan
                   (yielding), the oracle's gripper and slide commands follow the same clock.
The last actor layer starts at zero: residual 0, rate 1 = the token-free oracle.

Observation (built here, the env's own observation is replaced): per arm measured joints / gripper / slide, joint
velocities, the oracle's commanded joints / slide / gripper, stage one-hot, gripper position, current task vessel and
destination, task progress; episode time; the oracle's base action. Interaction features (V4R_FEAT):
  none  - nothing more
  pred  - flowcoll 'pred': per arm [current capsule clearance, constant-velocity predicted min clearance over
          V4R_HOR s, time to collision] (privileged sim state, upper reference)
  d4p   - flowcoll 'd4rttok' (main method): D4RT-style 4D tracks of the partner arm seen from the D435 (emulated with
          the real OpenD4RT residual bank + occlusion), learned 0.5 s trajectory prior (FLOW_PRIOR), per arm
          [clearance, predicted min clearance, TTC] + 8 partner track tokens; d4cv = same without the prior (CV)
Critic: the same plus the true current clearance.

Reward (flowcoll shapelag): +1 per task placed (judged when the arm finishes it), +V4R_BONUS when the whole episode
succeeds, -V4R_WTIME per step while an episode runs (speed), dense distance shaping -V4R_WSHAPE * relu(D0 - clr) / D0
(+ half of it on the predicted clearance), PID-Lagrangian penalty lambda * 1[clr < V4R_DSAFE] (budget V4R_BUDGET).
An RL episode = one oracle episode (dones are emitted when the oracle judges an episode).

Logs a V4R line every V4R_LOG oracle episodes. V4R_ZERO=1 zeroes the residual (base evaluation under the same metrics).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch


def _f(k, d):
    return float(os.environ.get(k, d))


FEAT = os.environ.get("V4R_FEAT", "pred")
JSCALE = _f("V4R_JSCALE", 0.15)
RATE = _f("V4R_RATE", 1.0)
RATE_MAX = _f("V4R_RATE_MAX", 1.0)  # > 1: the policy may also run an arm's plan clock faster (time scaling both ways)
DSAFE = _f("V4R_DSAFE", 0.02)
RAD = _f("V4R_RAD", 0.03)
HOR = _f("V4R_HOR", 0.5)
W_TIME = _f("V4R_WTIME", 1.0 / 900.0)
W_SHAPE = _f("V4R_WSHAPE", 0.5)
D0 = _f("V4R_D0", 0.05)
BONUS = _f("V4R_BONUS", 1.0)
BUDGET = _f("V4R_BUDGET", 0.001)
ZERO = os.environ.get("V4R_ZERO", "0") == "1"
WORKERS = int(os.environ.get("V4R_WORKERS", "1"))  # > 1: the per-env oracle (planner IK) in that many forked processes
LOG_EVERY = int(_f("V4R_LOG", 64))
# V4R_ZONE=1 (user 11/24: "追蹤到點 把他附近的路徑推估成一個真空區域 就可以同步提高速度"): deterministic space-time
# velocity tuning on the oracle paths. The partner's D4RT tracks + their 0.5 s predicted motion = a keep-out region in
# space-time; each arm checks its OWN planned path (FK of the plan ahead, from the oracle) against it for a set of
# plan-clock rates and runs at the fastest rate whose swept path stays clear (up to V4R_RATE_MAX), slows / stops /
# backs up along its path only where the paths actually cross. Replaces the policy's rate dims (needs FEAT d4cv/d4p).
ZONE = os.environ.get("V4R_ZONE", "0") == "1"
ZONE_DZ = _f("V4R_ZONE_DZ", 0.012)  # clearance kept to the predicted partner points (beyond both radii)
ZONE_YIELD = _f("V4R_ZONE_YIELD", 0.015)  # extra margin of the lower-priority arm (breaks the symmetry)
ZONE_SIG = _f("V4R_ZONE_SIG", 0.03)  # + m per s of look-ahead (prediction uncertainty grows with time)
ZONE_UP = _f("V4R_ZONE_UP", 0.1)  # max rate increase per control step (slowing down is immediate)
ZONE_BACK = _f("V4R_ZONE_BACK", -0.5)  # lowest rate (< 0 = back up along the own path)
ZONE_FASTM = _f("V4R_ZONE_FASTM", 0.0)  # extra clearance needed to run faster than planned (at RATE_MAX)
ZONE_BLK = int(_f("V4R_ZONE_BLK", 15))  # stalled control steps before the deadlock relief (lower-priority arm)
ZONE_DMIN = _f("V4R_ZONE_DMIN", 0.004)  # raw predicted clearance kept while creeping out of a deadlock
ZONE_DS = 1.0 / 16.0
ZONE_S0 = min(0.0, ZONE_BACK) * 0.5
ZONE_K = int(round((max(RATE_MAX, 1.0) * 0.5 - ZONE_S0) / ZONE_DS)) + 2
ZONE_RATES = sorted({ZONE_BACK, 0.0, 0.25, 0.5, 0.75, 1.0} | ({1.25, RATE_MAX} if RATE_MAX > 1.0 else set()))
MOVE_V = _f("V4R_MOVE_V", 0.15)  # rad/s: an arm 'moves' (concurrency metric both_mv / par)
ZONE_CHAIN = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
STAGES = ("idle", "pick", "wait_row", "carry", "place", "home", "park", "parked")
ARM_NAMES = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def segment_distance(p1, q1, p2, q2, eps: float = 1e-9):
    """Closest distance between segments (Ericson 5.1.9), broadcast over leading dims (flowcoll.geometry)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    den = a * e - b * b
    s = torch.where(den > eps, ((b * f - c * e) / den.clamp_min(eps)).clamp(0, 1), torch.zeros_like(a))
    t = (b * s + f) / e.clamp_min(eps)
    tc = t.clamp(0, 1)
    s = torch.where((t < 0) | (t > 1), ((b * tc - c) / a.clamp_min(eps)).clamp(0, 1), s)
    t = tc
    s = torch.where(a <= eps, torch.zeros_like(s), s)
    t = torch.where(e <= eps, torch.zeros_like(t), t)
    return ((p1 + d1 * s.unsqueeze(-1)) - (p2 + d2 * t.unsqueeze(-1))).norm(dim=-1)


class PIDLagrangian:  # flowcoll.train.PIDLagrangian
    def __init__(self):
        self.kp, self.ki = _f("V4R_KP", 20.0), _f("V4R_KI", 2.0)
        self.lam0 = _f("V4R_LAMBDA0", 0.1)
        self.lam, self.integral = self.lam0, 0.0
        self.lmax = _f("V4R_LAMBDA_MAX", 5.0)

    def update(self, cost):
        err = cost - BUDGET
        self.integral = max(0.0, self.integral + err)
        self.lam = min(self.lmax, max(0.0, self.lam0 + self.kp * err + self.ki * self.integral))
        return self.lam


class Capsules:
    """Arm capsules between consecutive link origins (+ gripper -> jaw) per arm, from Isaac body positions."""

    def __init__(self, env, robots):
        self.robots = robots
        self.pairs, self.rads = [], []
        for r in robots:
            names = list(r.body_names)
            idx = [names.index(n) for n in ARM_NAMES if n in names]
            jaw = [i for i, n in enumerate(names) if "jaw" in n.lower()]
            pairs = list(zip(idx[:-1], idx[1:])) + [(names.index("gripper"), j) for j in jaw[:1]]
            for a_, b_ in (("gripper", "fixed_seg3"), ("moving_jaw_so101_v1", "moving_seg3")):  # Fin-Ray blade tips
                if a_ in names and b_ in names:
                    pairs.append((names.index(a_), names.index(b_)))
            self.pairs.append(pairs)
            rad = []
            for a_, b_ in pairs:  # per-part radius: links, gripper body, thin Fin-Ray blades (11/24: one 3 cm radius
                # for all parts made the idle HOME pose - blade tips 8 cm apart - read as 2.3 cm clearance)
                nb = names[b_]
                rad.append(_f("V4R_R_BLADE", 0.008) if "seg" in nb else
                           _f("V4R_R_GRIP", 0.02) if nb in ("gripper",) or "jaw" in nb else _f("V4R_R_LINK", 0.025))
            self.rads.append(torch.tensor(rad, device=env.device))
            print(f"V4R_CAPSULES bodies={names} pairs={[(names[a], names[b]) for a, b in pairs]} radii={rad}", flush=True)
        self.times = torch.linspace(0.0, HOR, 6, device=env.device)

    def segs(self, a, dt=0.0):
        r = self.robots[a]
        p = _t(r.data.body_pos_w)
        if dt:
            p = p + dt * _t(r.data.body_lin_vel_w)
        i = torch.tensor([x for x, _ in self.pairs[a]], device=p.device)
        j = torch.tensor([y for _, y in self.pairs[a]], device=p.device)
        return p[:, i], p[:, j]

    def clearance(self, dt=0.0):
        pl, ql = self.segs(0, dt)
        pr, qr = self.segs(1, dt)
        d = segment_distance(pl[:, :, None], ql[:, :, None], pr[:, None], qr[:, None])             - self.rads[0][None, :, None] - self.rads[1][None, None, :]
        if os.environ.get("V4R_DBG") == "1" and dt == 0.0:
            self.ndbg = getattr(self, "ndbg", 0) + 1
            if self.ndbg in (2, 50, 200, 400):
                for a in range(2):
                    r = self.robots[a]
                    p = _t(r.data.body_pos_w)[0]
                    print(f"V4R_DBG step={self.ndbg} arm={a} " + " ".join(f"{n}={[round(v, 3) for v in p[i].tolist()]}" for i, n in enumerate(r.body_names)), flush=True)
                print(f"V4R_DBG pairdist env0 (L seg x R seg, minus 2R): {d[0].round(decimals=3).tolist()}", flush=True)
        return d.flatten(1).min(1).values

    def features(self):
        """current clearance, CV-predicted min clearance over HOR s, time to collision (both arms extrapolated)."""
        per = torch.stack([self.clearance(float(t)) for t in self.times], 1)  # (N,T)
        hit = per < DSAFE
        ttc = torch.where(hit.any(1), self.times[hit.float().argmax(1)], torch.full_like(per[:, 0], HOR * 2))
        return per[:, 0], per.min(1).values, ttc


def make_script_class():
    from . import oracle_cup_basket_v4 as O

    class TrainScript(O.CupBasketScriptV4):
        """Endless episodes, per-arm plan-clock rate, task / episode events for the reward."""

        def __init__(self, env):
            os.environ["V4_EPISODES"] = os.environ.get("V4_EPISODES", "1000000000")
            super().__init__(env)
            self.target, self.ep_list, self.wanted = 10 ** 9, None, set()
            self.rate = np.ones((self.n, 2), np.float32)
            self.kprev = np.zeros((self.n, 2), np.int64)
            self.task_rew = np.zeros(self.n, np.float32)
            self.finished = []  # (row, res) judged during the last act()
            self.ep_stats = []
            self.info = np.zeros((self.n, 2, 16), np.float32)  # per arm: cmd 7, stage index, task 8 (obs)
            self.alive = np.zeros(self.n, bool)
            self.srate = np.ones((self.n, 2), np.float32)  # V4R_SCHED: scheduled plan-clock rates (log / overlay)
            self.fut = None  # V4R_ZONE: (n,2,K,Sg,2,3) own planned capsules ahead (desk frame)

        def _start(self, rows):
            super()._start(rows)
            for r in rows:
                self.kprev[r] = 0

        def _credit(self, r, ep):
            for a, s in enumerate(O.SIDES):
                arm = ep.arms[s]
                for k in range(int(self.kprev[r, a]), min(arm.k, len(arm.tasks))):
                    i, j = arm.tasks[k]
                    self.task_rew[r] += float(bool(ep.placed(i, j)))
                self.kprev[r, a] = max(self.kprev[r, a], arm.k)

        def _finish(self, r, why=None):
            ep = self.eps[r]
            self._credit(r, ep)
            res = ep.result(why)
            self.eps[r] = None
            res.pop("diag", None)
            self.finished.append((r, res))
            self.pending.append(r)

        def act(self):
            for r in range(self.n):  # plan-clock rate < 1: hold the clock back by (1 - rate) of a control step
                ep = self.eps[r]
                if ep is None:
                    continue
                for a, s in enumerate(O.SIDES):
                    arm = ep.arms[s]
                    if arm.plan is not None and self.rate[r, a] != 1.0:
                        arm.t0 = min(arm.t0 + (1.0 - float(self.rate[r, a])) * O.CTRL_DT, ep.t)
            out = super().act()
            self.info[:] = 0.0
            for r in range(self.n):
                if self.eps[r] is not None:
                    self._credit(r, self.eps[r])
                    self.info[r] = _info_row(self.eps[r])
                    if ZONE:
                        f_ = _own_future(self.eps[r], _zone_off())
                        if self.fut is None:
                            self.fut = np.zeros((self.n,) + f_.shape, np.float32)
                            self.zcap = np.ones((self.n, 2), np.float32)
                        self.fut[r] = f_
                        self.zcap[r] = _zone_cap(self.eps[r])
                self.alive[r] = self.eps[r] is not None
            return out

    if WORKERS <= 1:
        return TrainScript

    class ParScript(TrainScript):
        """TrainScript with the per-env oracle (planner IK = the bottleneck) in V4R_WORKERS forked processes; worker w
        owns the envs r % W == w (their Episodes, PD integrators, task credit). Isaac I/O stays in this process."""

        def __init__(self, env):
            super().__init__(env)
            import multiprocessing as mp

            ctx = mp.get_context("fork")
            self.W = WORKERS
            self.pipes, self.procs = [], []
            self.q_start = [[] for _ in range(self.W)]
            self.q_kill = [[] for _ in range(self.W)]
            self._kp_sent = False
            for w in range(self.W):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_par_worker, args=(self, O, w, self.W, b), daemon=True)
                p.start()
                b.close()
                self.pipes.append(a)
                self.procs.append(p)
            print(f"V4R_PAR workers={self.W} pids={[p.pid for p in self.procs]}", flush=True)

        def _start(self, rows):
            super()._start(rows)
            for r in rows:
                ep = self.eps[r]
                self.q_start[r % self.W].append((r, ep.idx, ep.lay, np.array(self.slide0[r])))
                self.eps[r] = None
                self.alive[r] = True

        def reset(self, ids):
            for r in ids.tolist():
                if self.alive[r]:
                    self.q_kill[r % self.W].append((r, "env_reset(dropped_off_table)"))
                    self.alive[r] = False
                if r not in self.pending:
                    self.pending.append(r)

        def act(self):
            import pickle

            if self.pending:
                rows, self.pending = list(self.pending), []
                self._start(rows)
            self._snapshot()
            kpkd = None if self._kp_sent else (self.kp, self.kd)
            self._kp_sent = True
            common = pickle.dumps((self.snap, self.rate, kpkd), protocol=pickle.HIGHEST_PROTOCOL)
            for w in range(self.W):
                self.pipes[w].send_bytes(common)
                self.pipes[w].send((self.q_start[w], self.q_kill[w]))
                self.q_start[w], self.q_kill[w] = [], []
            n = self.n
            act = np.zeros((n, 12), np.float32)
            grip_t = np.full((n, 2), O.GRIP_OPEN, np.float32)
            slide_t = np.zeros((n, 2), np.float32)
            hold = np.zeros(n, bool)
            self.info[:] = 0.0
            for w in range(self.W):
                m = self.pipes[w].recv()
                if m[0] == "err":
                    raise RuntimeError(f"V4R_PAR worker {w} failed:\n{m[1]}")
                _, rows, a_, g_, s_, h_, tr_, in_, al_, fin, fu_ = m
                if fu_ is not None and isinstance(fu_[0], str):
                    self.srate[rows] = fu_[1]
                elif fu_ is not None:
                    if self.fut is None:
                        self.fut = np.zeros((n,) + fu_[0].shape[1:], np.float32)
                        self.zcap = np.ones((n, 2), np.float32)
                    self.fut[rows], self.zcap[rows] = fu_
                act[rows], grip_t[rows], slide_t[rows], hold[rows] = a_, g_, s_, h_
                self.task_rew[rows] += tr_
                self.info[rows] = in_
                self.alive[rows] = al_
                for r, res in fin:
                    self.finished.append((r, res))
                    if r not in self.pending:
                        self.pending.append(r)
            for r in np.nonzero(hold)[0]:
                for a, s in enumerate(O.SIDES):
                    act[r, 6 * a: 6 * a + 5] = 0.0
                    act[r, 6 * a + 5] = 1.0
                    slide_t[r, a] = self.snap["x"][s][r, 5]
            self.grip_t[:] = torch.tensor(grip_t, device=self.dev)
            st_ = O.T._state(self.env)
            tgt = torch.tensor(slide_t, device=self.dev)
            for a, robot in enumerate(self.robots):
                robot.set_joint_position_target_index(target=tgt[:, a:a + 1].contiguous(), joint_ids=[self.sid[a]])
            st_["slide_target"][:] = tgt
            st_["slide_q"][:] = torch.tensor(np.stack([self.snap["x"][s][:, 5] for s in O.SIDES], -1), device=self.dev,
                                             dtype=torch.float32)
            self.steps += 1
            return torch.tensor(act, device=self.dev)

    return ParScript


def _zone_geom(kin, s):
    """Own-arm model for the zone check on planner.Kin's MuJoCo model: chain body ids (consecutive pairs = capsules),
    4 Fin-Ray pad geoms per blade (spheres), radii per segment (chain: link .025 / gripper .02; pads .008)."""
    if hasattr(kin, "_zone"):
        return kin._zone
    import mujoco

    m = kin.m
    if not hasattr(kin, "pads"):
        kin._clear_sets()
    chain = []
    for n in ZONE_CHAIN:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{n}")
        if b >= 0:
            chain.append(b)
    pads = []
    for link in ("fixed", "moving"):
        g = [p for p in kin.pads if f"_{link}_seg" in m.body(m.geom_bodyid[p]).name]
        if g:
            pads += [g[int(i)] for i in np.linspace(0, len(g) - 1, 4).round()]
    rad = [_f("V4R_R_GRIP", 0.02) if ZONE_CHAIN[k + 1] in ("gripper", "moving_jaw_so101_v1") else _f("V4R_R_LINK", 0.025)
           for k in range(len(chain) - 1)] + [_f("V4R_R_BLADE", 0.008)] * len(pads)
    kin._zone = (np.array(chain), np.array(pads, dtype=np.int64), np.array(rad, np.float32))
    print(f"V4R_ZONE geom {s}: chain={[m.body(b).name for b in chain]} pads={len(pads)} rads={rad}", flush=True)
    return kin._zone


def _own_future(ep, off):
    """(2, K, Sg, 2, 3) float32: each arm's own capsules (desk frame) at plan-clock offsets ``off`` s from now along its
    current plan (held at the plan's end beyond it; at the current command without a plan)."""
    import mujoco

    from . import oracle_cup_basket_v4 as O

    out = None
    for a, s in enumerate(O.SIDES):
        arm = ep.arms[s]
        kin = arm.kin
        chain, pads, _ = _zone_geom(kin, s)
        if out is None:
            out = np.zeros((2, len(off), len(chain) - 1 + len(pads), 2, 3), np.float32)
        d = kin.d
        now = ep.t - arm.t0
        for k, o in enumerate(off):
            if arm.plan is not None:
                x = arm.plan.at(max(0.0, now + float(o)))[1]
            else:
                x = np.r_[arm.q_cmd, arm.slide_cmd, arm.grip_cmd]
            d.qpos[kin.qa] = x[:5]
            d.qpos[kin.qs] = x[5]
            d.qpos[kin.ids.grip_q[s]] = x[6]
            mujoco.mj_kinematics(kin.m, d)
            p = d.xpos[chain]
            out[a, k, : len(chain) - 1, 0] = p[:-1]
            out[a, k, : len(chain) - 1, 1] = p[1:]
            g = d.geom_xpos[pads]
            out[a, k, len(chain) - 1:, 0] = g
            out[a, k, len(chain) - 1:, 1] = g
    return out


ZONE_FAST = set(os.environ.get("V4R_ZONE_FAST", "approach,raise,retract,carry,park,prep,hold,wait").split(","))


def _zone_cap(ep):
    from . import oracle_cup_basket_v4 as O

    out = np.ones(2, np.float32)
    for a, s in enumerate(O.SIDES):
        arm = ep.arms[s]
        name = arm.plan.at(max(0.0, ep.t - arm.t0))[0] if arm.plan is not None else "hold"
        out[a] = RATE_MAX if name in ZONE_FAST else 1.0
    return out


def _zone_off():
    return ZONE_S0 + ZONE_DS * np.arange(ZONE_K)


def _pt_seg(p, a, b, eps=1e-9):
    """Distance of points p to segments a-b, broadcast."""
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(eps)).clamp(0, 1)
    return (p - (a + ab * t.unsqueeze(-1))).norm(dim=-1)


def zone_rates(st, S, env):
    """Per env / arm: fastest plan-clock rate whose own swept path (FK of the plan) stays out of the partner's D4RT
    space-time keep-out region over the D4RT horizon. Returns (n,2) numpy or None."""
    d4, fut = st.get("d4"), getattr(S, "fut", None)
    if d4 is None or fut is None:
        return None
    dev = env.device
    anchor, disp, tracked = d4
    n, P2 = anchor.shape[:2]
    P = P2 // 2
    F = disp.shape[2]
    dt = float(st["ff"].dt)
    pts = torch.cat((anchor[:, :, None], anchor[:, :, None] + disp), 2)  # (n,2P,J,3), J = F+1 (tau 0 .. F dt)
    pts = torch.where(tracked[..., None, None], pts, torch.full_like(pts, 10.0))
    tau = torch.arange(F + 1, device=dev, dtype=torch.float32) * dt
    O = torch.as_tensor(fut, device=dev) + st["zone_shift"]  # (n,2,K,Sg,2,3) desk -> env-local
    rates = torch.tensor(ZONE_RATES, device=dev, dtype=torch.float32)
    k = ((rates[:, None] * tau[None] - ZONE_S0) / ZONE_DS).round().long().clamp(0, ZONE_K - 1)  # (C,J)
    margin = ZONE_SIG * tau  # (J,)
    clr = []
    for a in range(2):
        sl = slice(P, P2) if a == 0 else slice(0, P)
        pb = pts[:, sl].permute(0, 2, 1, 3)  # (n,J,P,3) partner points at tau_j
        seg = O[:, a][:, k]  # (n,C,J,Sg,2,3) own capsules at plan offset rate x tau_j
        dd = _pt_seg(pb[:, None, :, None], seg[..., 0, :].unsqueeze(-2), seg[..., 1, :].unsqueeze(-2))  # (n,C,J,Sg,P)
        dd = dd - st["zone_ro"][a].view(1, 1, 1, -1, 1) - st["zone_rp"][1 - a].view(1, 1, 1, 1, -1)
        clr.append(dd.amin((3, 4)))  # (n,C,J) raw predicted clearance
    clr = torch.stack(clr, 1)  # (n,2,C,J)
    c0 = clr[..., 0].amax(-1)  # now (the same for every rate): not controllable
    cf_r = clr[..., 1:].amin(-1)  # (n,2,C) raw min over the look-ahead
    cf = (clr[..., 1:] - margin[1:]).amin(-1)  # with the growing prediction-uncertainty margin
    # priority: an arm holding a vessel (carry / place) > picking > the rest; tie -> left. The other arm keeps the
    # larger margin, so when both paths cross the same spot the lower-priority one yields first.
    si = torch.as_tensor(S.info[:, :, 7], device=dev)
    sc = torch.zeros_like(si)
    for name, v in (("carry", 3), ("place", 3), ("wait_row", 2), ("pick", 2), ("home", 1)):
        sc = torch.where(si == STAGES.index(name), torch.full_like(sc, v), sc)
    hi0 = sc[:, 0] >= sc[:, 1]
    need = torch.stack((torch.where(hi0, ZONE_DZ, ZONE_DZ + ZONE_YIELD), torch.where(hi0, ZONE_DZ + ZONE_YIELD, ZONE_DZ)), 1)
    # feasible: the swept own path stays clear of the partner's predicted region, or (already inside the margin) it
    # does not get any closer than now
    # speed & separation: running faster than planned (rate > 1) needs ZONE_FASTM more predicted clearance at RATE_MAX
    fastm = ZONE_FASTM * (rates - 1.0).clamp_min(0.0) / max(RATE_MAX - 1.0, 1e-6)
    blk = st.get("zblk")
    blk = torch.zeros_like(need) if blk is None else blk
    # deadlock relief (11/25: 40/512 episodes stalled until the time-out - crossing paths, both arms waiting 3-5 cm
    # apart): an arm stalled ZONE_BLK steps (lower priority) / 2x (higher) only keeps ZONE_DMIN of raw predicted
    # clearance (no uncertainty / yield margin) and creeps through
    lo = torch.stack((~hi0, hi0), 1)
    tight = blk >= torch.where(lo, ZONE_BLK, 2 * ZONE_BLK)
    cf_use = torch.where(tight[..., None], cf_r, cf)
    need = torch.where(tight, torch.full_like(need, ZONE_DMIN), need)
    feas = (cf_use >= need[..., None] + fastm.view(1, 1, -1)) | ((cf_r >= c0[..., None] - 0.001) & (rates <= 1.0).view(1, 1, -1))
    r_feas = torch.where(feas, rates.view(1, 1, -1), torch.full_like(cf, -9.0)).amax(-1)
    r_best = rates[(cf_r - 1e-4 * rates.abs().view(1, 1, -1)).argmax(-1)]  # nothing clears: most clearance (ties -> 0)
    tgt = torch.where(feas.any(-1), r_feas, r_best)
    cap = getattr(S, "zcap", None)
    if cap is not None:  # fast (> 1) only on free-space segments: grasp / release keep the planned speed
        tgt = torch.minimum(tgt, torch.as_tensor(cap, device=dev))
    prev = st.get("zone_prev")
    if prev is None:
        prev = torch.ones_like(tgt)
    out = torch.minimum(tgt, prev + ZONE_UP)
    alive = torch.as_tensor(S.alive, device=dev)[:, None]
    out = torch.where(alive, out, torch.ones_like(out))
    st["zone_prev"] = out
    st["zone_clr"] = cf
    i1 = ZONE_RATES.index(1.0)
    st["zdbg"] = torch.stack((si.float(), out, cf[..., i1], c0, sc.float()), -1)  # (n,2,5) for the episode log
    st["zblk"] = torch.where(alive, torch.where(out <= 0.25, blk + 1, (blk - 2).clamp_min(0)), torch.zeros_like(blk))
    return out.cpu().numpy()


# ---------------------------------------------------------------------------------------------------------------
# V4R_SCHED=1 (user 11/25, plan A): coordination-diagram scheduling = the TEACHER. Whenever either arm gets a new plan,
# both arms' remaining planned paths (known to the oracle) are laid out on a 2D grid (left progress x right progress,
# DU s of plan time per cell); cells whose capsule clearance < V4R_SCHED_D are obstacles. A wavefront search over
# wall time (DT per layer, per-arm moves of -1..3 cells = rate -0.5..1.5, > 1 only on free-space segments) gives the
# minimum-time, collision-free, deadlock-free joint timing (O'Donnell & Lozano-Perez 1989; Mohri et al. 1992; backing
# up along the own path allowed, cf. arXiv 2401.08443). Both arms then follow that timing (plan clocks remapped).
SCHED = os.environ.get("V4R_SCHED", "0") == "1"
SCHED_D = _f("V4R_SCHED_D", 0.015)
SCHED_DU = _f("V4R_SCHED_DU", 0.1)
SCHED_DT = 2.0 * SCHED_DU  # a move of 2 cells per layer = planned speed
SCHED_HMAX = _f("V4R_SCHED_HMAX", 8.0)  # s of each arm's plan ahead on the grid
SCHED_PERIOD = _f("V4R_SCHED_PERIOD", 1.0)
SCHED_DRIFT = _f("V4R_SCHED_DRIFT", 0.15)  # s of plan time off the schedule (gates, clamps) -> re-solve  # re-solve this often while the goal corner is unreachable
_SCHED_MOVES = sorted({(a, b) for a in (-1, 0, 1, 2, 3) for b in (-1, 0, 1, 2, 3)}, key=lambda m: (-(m[0] + m[1]), abs(m[0] - m[1])))


def _segdist_np(p1, q1, p2, q2, eps=1e-9):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > eps, np.clip((b * f - c * e) / np.maximum(den, eps), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, eps)
    tc = np.clip(t, 0, 1)
    s = np.where((t < 0) | (t > 1), np.clip((b * tc - c) / np.maximum(a, eps), 0, 1), s)
    s = np.where(a <= eps, 0.0, s)
    t = np.where(e <= eps, 0.0, tc)
    return np.linalg.norm((p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None]), axis=-1)


def _caps_at(arm, s, us):
    """Own capsules (len(us), Sg, 2, 3) desk frame + segment names along the arm's plan at plan times us."""
    import mujoco

    kin = arm.kin
    chain, pads, _ = _zone_geom(kin, s)
    out = np.zeros((len(us), len(chain) - 1 + len(pads), 2, 3))
    names = []
    d = kin.d
    for k, u in enumerate(us):
        if arm.plan is not None:
            nm, x = arm.plan.at(float(u))
        else:
            nm, x = "hold", np.r_[arm.q_cmd, arm.slide_cmd, arm.grip_cmd]
        names.append(nm)
        d.qpos[kin.qa] = x[:5]
        d.qpos[kin.qs] = x[5]
        d.qpos[kin.ids.grip_q[s]] = x[6]
        mujoco.mj_kinematics(kin.m, d)
        p = d.xpos[chain]
        out[k, : len(chain) - 1, 0], out[k, : len(chain) - 1, 1] = p[:-1], p[1:]
        g = d.geom_xpos[pads]
        out[k, len(chain) - 1:, 0] = g
        out[k, len(chain) - 1:, 1] = g
    return out, names


def _sched_solve(ep):
    """Joint timing of both arms' remaining plans (see SCHED). Stores arm._sched = (t_start, plan times per layer)."""
    from . import oracle_cup_basket_v4 as O

    tic = time.perf_counter()
    arms = [ep.arms[s] for s in O.SIDES]
    us, caps, kmax, rad = [], [], [], []
    for a, s in enumerate(O.SIDES):
        arm = arms[a]
        if arm.plan is not None:
            u0, T = max(0.0, ep.t - arm.t0), arm.plan.T
        else:
            u0, T = 0.0, 0.0
        end = min(T, u0 + SCHED_HMAX)
        m = max(1, int(math.ceil((end - u0) / SCHED_DU - 1e-6)) + 1)
        u = np.minimum(u0 + SCHED_DU * np.arange(m), max(end, u0))
        c, names = _caps_at(arm, s, u)
        us.append(u)
        caps.append(c)
        kmax.append(np.array([3 if (RATE_MAX > 1.0 and nm in ZONE_FAST) else 2 for nm in names]))
        rad.append(_zone_geom(arm.kin, s)[2])
    MA, MB = len(us[0]), len(us[1])
    # clearance grid: bounding-sphere prefilter, exact capsule distance on the near cells only
    cen = [c.mean((1, 2)) for c in caps]
    rb = [np.linalg.norm(c - cn[:, None, None], axis=-1).max((1, 2)) + rr.max() for c, cn, rr in zip(caps, cen, rad)]
    dc = np.linalg.norm(cen[0][:, None] - cen[1][None], axis=-1) - rb[0][:, None] - rb[1][None]
    free = np.ones((MA, MB), bool)
    ii, jj = np.nonzero(dc < SCHED_D)
    if len(ii):
        A, B = caps[0][ii], caps[1][jj]  # (K,Sg,2,3)
        dd = _segdist_np(A[:, :, None, 0], A[:, :, None, 1], B[:, None, :, 0], B[:, None, :, 1])
        dd = dd - rad[0][None, :, None] - rad[1][None, None, :]
        free[ii, jj] = dd.min((1, 2)) >= SCHED_D
    free[0, 0] = True
    layer = np.full((MA, MB), -1, np.int32)
    par = np.full((MA, MB, 2), -1, np.int32)
    layer[0, 0] = 0
    front_i, front_j = np.array([0]), np.array([0])
    L, LMAX = 0, int(3 * (MA + MB)) + 20
    while len(front_i) and layer[MA - 1, MB - 1] < 0 and L < LMAX:
        L += 1
        ni, nj, pi, pj = [], [], [], []
        taken = np.zeros((MA, MB), bool)
        for ka, kb in _SCHED_MOVES:
            ok = (ka <= kmax[0][front_i]) & (kb <= kmax[1][front_j])
            si, sj = front_i[ok], front_j[ok]
            di, dj = np.clip(si + ka, 0, MA - 1), np.clip(sj + kb, 0, MB - 1)
            m = free[di, dj] & (layer[di, dj] < 0) & ~taken[di, dj]
            di, dj, si, sj = di[m], dj[m], si[m], sj[m]
            flat, first = np.unique(di * MB + dj, return_index=True)
            di, dj, si, sj = di[first], dj[first], si[first], sj[first]
            taken[di, dj] = True
            ni.append(di), nj.append(dj), pi.append(si), pj.append(sj)
        front_i, front_j = np.concatenate(ni), np.concatenate(nj)
        layer[front_i, front_j] = L
        par[front_i, front_j, 0], par[front_i, front_j, 1] = np.concatenate(pi), np.concatenate(pj)
    partial = layer[MA - 1, MB - 1] < 0
    if partial:  # furthest reachable joint progress, earliest
        ri, rj = np.nonzero(layer >= 0)
        sc = ri / max(MA - 1, 1) + rj / max(MB - 1, 1) - 1e-3 * layer[ri, rj]
        k = int(np.argmax(sc))
        gi, gj = int(ri[k]), int(rj[k])
    else:
        gi, gj = MA - 1, MB - 1
    path = [(gi, gj)]
    while path[-1] != (0, 0):
        i, j = path[-1]
        path.append((int(par[i, j, 0]), int(par[i, j, 1])))
    path = path[::-1]
    for a, arm in enumerate(arms):
        idx = np.array([p[a] for p in path])
        arm._sched = (ep.t, us[a][idx], partial)
        arm._sched_plan = arm.plan
    ep._sched_t = ep.t
    ep._sched_n = getattr(ep, "_sched_n", 0) + 1
    ep._sched_partial = getattr(ep, "_sched_partial", 0) + int(partial)
    ep._sched_sec = getattr(ep, "_sched_sec", 0.0) + time.perf_counter() - tic


def _sched_apply(ep):
    """Before ep.step(): remap each arm's plan clock to its scheduled plan time now (arm._srate = scheduled rate)."""
    from . import oracle_cup_basket_v4 as O

    for s in O.SIDES:
        arm = ep.arms[s]
        sc = getattr(arm, "_sched", None)
        arm._srate = 1.0
        if sc is None or arm.plan is None or getattr(arm, "_sched_plan", None) is not arm.plan:
            continue
        t0, kn, partial = sc
        tt = ep.t - t0
        grid = SCHED_DT * np.arange(len(kn))
        if tt <= grid[-1]:
            u = float(np.interp(tt, grid, kn))
            u1 = float(np.interp(tt + O.CTRL_DT, grid, kn))
            arm._srate = (u1 - u) / O.CTRL_DT
        else:
            arm._srate = 0.0 if partial else 1.0
        # incremental (like the plan-clock rate): the oracle's own gates (hold the clock until the Isaac arm tracks
        # the segment start) keep working; the drift they cause triggers a re-solve in _sched_update
        arm.t0 = min(arm.t0 + (1.0 - arm._srate) * O.CTRL_DT, ep.t)


def _sched_update(ep):
    """After ep.step(): re-solve when either arm has a new plan, or periodically while the solution is partial."""
    from . import oracle_cup_basket_v4 as O

    new = any(ep.arms[s].plan is not None and getattr(ep.arms[s], "_sched_plan", None) is not ep.arms[s].plan for s in O.SIDES)
    part = any(getattr(ep.arms[s], "_sched", (0, 0, False))[2] for s in O.SIDES)
    drift = False
    for s in O.SIDES:
        arm = ep.arms[s]
        sc = getattr(arm, "_sched", None)
        if sc is None or arm.plan is None:
            continue
        tt = ep.t - sc[0]
        grid = SCHED_DT * np.arange(len(sc[1]))
        u_s = float(np.interp(tt, grid, sc[1])) if tt <= grid[-1] else float(sc[1][-1]) + (0.0 if sc[2] else tt - grid[-1])
        if abs(min(ep.t - arm.t0, arm.plan.T) - min(u_s, arm.plan.T)) > SCHED_DRIFT:
            drift = True
    if new or drift or (part and ep.t - getattr(ep, "_sched_t", -9.0) >= SCHED_PERIOD):
        _sched_solve(ep)


def _info_row(ep):
    from . import oracle_cup_basket_v4 as O

    out = np.zeros((2, 16), np.float32)
    for a, s in enumerate(O.SIDES):
        arm = ep.arms[s]
        out[a, :7] = np.r_[arm.q_cmd, arm.slide_cmd, arm.grip_cmd]
        out[a, 7] = STAGES.index(arm.stage) if arm.stage in STAGES else -1
        if arm.k < len(arm.tasks):
            i, j = arm.tasks[arm.k]
            c, _ = ep.vessel(i)
            bx, by, _ = ep.baskets[j]
            out[a, 8:11] = c
            out[a, 11:13] = (bx, by)
            out[a, 13] = 1.0
        out[a, 14] = arm.k / max(len(arm.tasks), 1)
        out[a, 15] = ep.t / 60.0
    if TRACE and getattr(ep, "row", None) in TRACE:  # nvcomp 11/26: segment names / gate waits per arm (worker side)
        segs, gw, rt = [], [], []
        for s in O.SIDES:
            arm = ep.arms[s]
            segs.append(arm.plan.at(ep.t - arm.t0)[0] if arm.plan is not None else "-")
            gw.append(round(float(getattr(arm, "_gate_wait", 0.0)), 2))
            rt.append(round(float(getattr(arm, "_srate", 1.0)), 2))
        with open(os.path.join(os.environ.get("V4_OUT", "."), f"trseg_{os.getpid()}.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"r": int(ep.row), "t": round(float(ep.t), 3), "seg": segs, "gw": gw, "sr": rt,
                                 "st": [ep.arms[s].stage for s in O.SIDES]}) + chr(10))
    return out


def _par_worker(S, O, w, W, conn):
    """Forked worker: the oracle of envs r % W == w (same code path as CupBasketScriptV4.act + TrainScript.act)."""
    import pickle
    import traceback

    mine = [r for r in range(S.n) if r % W == w]
    rows = np.array(mine, dtype=np.int64)
    S.eps = [None] * S.n
    if not hasattr(S, "slide0"):
        S.slide0 = np.zeros((S.n, 2), np.float32)
    k = len(mine)
    while True:
        try:
            common = conn.recv_bytes()
            starts, kills = conn.recv()
        except (EOFError, OSError):
            os._exit(0)
        try:
            S.snap, S.rate, kpkd = pickle.loads(common)
            if kpkd is not None:
                S.kp, S.kd = kpkd
            S.task_rew[rows] = 0.0
            fin = []

            def finish(r, why=None, fin=fin):
                ep = S.eps[r]
                S._credit(r, ep)
                res = ep.result(why)
                res.pop("diag", None)
                res["sched"] = [getattr(ep, "_sched_n", 0), getattr(ep, "_sched_partial", 0), round(getattr(ep, "_sched_sec", 0.0), 2)]
                S.eps[r] = None
                fin.append((r, res))

            for r, why in kills:
                if S.eps[r] is not None:
                    finish(r, why)
            for r, idx, lay, s0 in starts:
                S.slide0[r] = s0
                S.eps[r] = O.Episode(S, r, idx, lay)
                S.I[r] = 0.0
                S.kprev[r] = 0
            act = np.zeros((k, 12), np.float32)
            grip = np.full((k, 2), O.GRIP_OPEN, np.float32)
            slide = np.zeros((k, 2), np.float32)
            hold = np.zeros(k, bool)
            info = np.zeros((k, 2, 16), np.float32)
            alive = np.zeros(k, bool)
            fut = None
            for jj, r in enumerate(mine):
                ep = S.eps[r]
                if ep is None:
                    hold[jj] = True
                    continue
                if SCHED:
                    _sched_apply(ep)
                else:
                    for a, s in enumerate(O.SIDES):  # TrainScript.act: plan-clock rate
                        arm = ep.arms[s]
                        if arm.plan is not None and S.rate[r, a] != 1.0:
                            arm.t0 = min(arm.t0 + (1.0 - float(S.rate[r, a])) * O.CTRL_DT, ep.t)
                ep.step()
                if SCHED and not ep.done:
                    _sched_update(ep)
                for a, s in enumerate(O.SIDES):  # CupBasketScriptV4.act, per env (copied)
                    arm = ep.arms[s]
                    x_cmd = np.r_[arm.q_cmd, arm.slide_cmd]
                    q_t = arm.q_cmd - O.DQ
                    ff = (S.km[a].gravity(x_cmd) / np.maximum(S.kp[a][r], 1e-3)) * S.FF if S.FF else 0.0
                    qm = S.snap["q_isaac"][s][r]
                    S.I[r, a] = np.clip(S.I[r, a] + S.KI * (q_t - qm), -S.I_MAX, S.I_MAX)
                    vff = 0.0
                    if S.VFF and arm.plan is not None:
                        tau = ep.t - arm.t0 - O.CTRL_DT
                        _, xa_ = arm.plan.at(tau + O.CTRL_DT)
                        _, xb_ = arm.plan.at(max(tau - O.CTRL_DT, 0.0))
                        vff = S.VFF * (xa_[:5] - xb_[:5]) / (2 * O.CTRL_DT) * S.kd[a][r] / np.maximum(S.kp[a][r], 1e-3)
                        vff = vff * (arm._srate if SCHED else float(S.rate[r, a]))  # plan speed x the clock rate
                    goal = q_t + ff + vff + S.I[r, a]
                    act[jj, 6 * a: 6 * a + 5] = np.clip((goal - qm) / S.scale, -1.0, 1.0)
                    act[jj, 6 * a + 5] = 1.0 if arm.grip_cmd > 0.5 * (O.GRIP_OPEN + O.P.GRIP_CLOSED) else -1.0
                    grip[jj, a] = arm.grip_cmd
                    slide[jj, a] = arm.slide_cmd
                if ep.done:
                    finish(r)
                else:
                    S._credit(r, ep)
                    info[jj] = _info_row(ep)
                    alive[jj] = True
                    if ZONE:
                        f_ = _own_future(ep, _zone_off())
                        if fut is None:
                            fut = (np.zeros((k,) + f_.shape, np.float32), np.ones((k, 2), np.float32))
                        fut[0][jj] = f_
                        fut[1][jj] = _zone_cap(ep)
                    if SCHED:
                        if fut is None:
                            fut = ("sched", np.ones((k, 2), np.float32))
                        fut[1][jj] = [getattr(ep.arms[s_], "_srate", 1.0) for s_ in O.SIDES]
            conn.send(("ok", rows, act, grip, slide, hold, S.task_rew[rows].copy(), info, alive, fin, fut))
        except Exception:  # noqa: BLE001
            conn.send(("err", traceback.format_exc()))


VIDEO = os.environ.get("V4R_VIDEO", "0") == "1"
TRACE = [int(x) for x in os.environ.get("V4R_TRACE", "").split(",") if x.strip()]


class Recorder:
    """V4R_VIDEO=1 (play): the first episode of envs 0 .. V4R_VID_ENVS-1 from the D435 top camera (WX_CAMS=1; the
    camera the D4RT emulation projects into), 15 fps, overlay: true arm-arm gap, plan-clock rates, D4RT partner tracks
    (green = visible, yellow = occluded but still tracked) with their 0.5 s predicted motion (cyan). Border: red =
    contact, orange = gap < V4R_DSAFE. Writes $V4_OUT/clips/<tag>_envNN_<ok|fail>.mp4 + index.jsonl, exits when done."""

    def __init__(self, env):
        self.n = min(int(_f("V4R_VID_ENVS", 8)), env.num_envs)
        sens = env.scene.sensors
        self.cam = "top_cam" if "top_cam" in sens else ("view_cam" if "view_cam" in sens else None)
        self.frames = {r: [] for r in range(self.n)}
        self.done = set()
        self.k = 0
        self.tag = os.environ.get("V4R_VID_TAG", FEAT)
        self.out = os.path.join(os.environ.get("V4_OUT", "."), "clips")
        os.makedirs(self.out, exist_ok=True)
        print(f"V4R_VIDEO cam={self.cam} envs={self.n} out={self.out}", flush=True)

    def _grab(self, env):
        x = env.scene.sensors[self.cam].data.output["rgb"]
        x = (x.torch if hasattr(x, "torch") else x)[: self.n, ..., :3]
        if x.is_floating_point():
            x = (x.clamp(0, 1) * 255) if float(x.max()) <= 1.0 else x.clamp(0, 255)
        return x.to(torch.uint8).cpu().numpy()

    def _project(self, env, r, pts):
        """Env-local points (M,3) -> pixel (u, v) in the video camera of env r (None = behind / outside)."""
        from isaaclab.utils.math import matrix_from_quat

        cam = env.scene.sensors[self.cam]
        K = _t(cam.data.intrinsic_matrices)[r]
        pos = _t(cam.data.pos_w)[r] - env.scene.env_origins[r]
        Rw = matrix_from_quat(_t(cam.data.quat_w_ros)[r:r + 1])[0]  # camera (ROS: x right, y down, z fwd) -> world
        c = (pts.to(Rw.dtype) - pos) @ Rw
        out = []
        H, W = _t(cam.data.output["rgb"]).shape[1:3]
        for x, y, z in c.tolist():
            if z < 1e-3:
                out.append(None)
                continue
            u, v = float(K[0, 0]) * x / z + float(K[0, 2]), float(K[1, 1]) * y / z + float(K[1, 2])
            out.append((u, v) if (0 <= u < W and 0 <= v < H) else None)
        return out

    def step(self, env, S, st):
        self.k += 1
        if self.cam is None or self.k % 2:
            return
        from PIL import Image, ImageDraw, ImageFont

        imgs = self._grab(env)
        try:
            font = ImageFont.load_default(size=16)
        except TypeError:
            font = ImageFont.load_default()
        d4 = st.get("d4")
        ff = st.get("ff")
        for r in range(self.n):
            if r in self.done:
                continue
            im = Image.fromarray(imgs[r])
            dr = ImageDraw.Draw(im)
            H, W = imgs[r].shape[:2]
            if d4 is not None and ff is not None:
                anchor, disp, tracked = d4[0][r:r + 1], d4[1][r:r + 1], d4[2][r]
                fut = anchor + disp[:, :, -1]
                uv, z, inside = ff.cam.project(anchor)
                vis = ff._visible(uv, z, inside)[0]  # visibility as the emulated D4RT camera sees it
                pix = self._project(env, r, torch.cat((anchor[0], fut[0]), 0))  # into THIS video camera
                P2 = anchor.shape[1]
                for p in range(P2):
                    if not bool(tracked[p]) or pix[p] is None or pix[P2 + p] is None:
                        continue
                    (u, v), (uf, vf) = pix[p], pix[P2 + p]
                    dr.line([(u, v), (uf, vf)], fill=(0, 220, 255), width=2)
                    col = (40, 230, 60) if bool(vis[p]) else (255, 210, 0)
                    dr.ellipse([u - 3, v - 3, u + 3, v + 3], fill=col)
            if ZONE and getattr(S, "fut", None) is not None and "zone_shift" in st:  # own planned path ahead (magenta)
                off = _zone_off()
                ks = np.nonzero((off >= 0) & (off <= 0.75))[0]
                for a in range(2):
                    p = torch.as_tensor(S.fut[r, a, ks, 3, 1], device=st["zone_shift"].device) + st["zone_shift"]
                    pix = [q for q in self._project(env, r, p) if q is not None]
                    if len(pix) > 1:
                        dr.line(pix, fill=(255, 60, 220), width=3)
            clr = float(st["clr"][r]) if "clr" in st else 9.0
            ep_t = float(S.info[r, 0, 15]) * 60.0
            rate = S.rate[r]
            txt = (f"{self.tag}  env {r}  t={ep_t:4.1f}s  gap={clr * 1000:5.0f} mm  "
                   f"rate L {rate[0]:.2f} R {rate[1]:.2f}")
            dr.rectangle([0, 0, W, 22], fill=(0, 0, 0))
            dr.text((6, 3), txt, fill=(255, 255, 255), font=font)
            if clr < 0 or clr < DSAFE:
                dr.rectangle([0, 0, W - 1, H - 1], outline=(255, 0, 0) if clr < 0 else (255, 150, 0), width=6)
            self.frames[r].append(np.asarray(im))

    def finish(self, r, res, epmin):
        if r >= self.n or r in self.done:
            return
        import imageio.v2 as iio

        self.done.add(r)
        fr = self.frames.pop(r, [])
        name = f"{self.tag}_env{r:02d}_{'ok' if res['ok'] else 'fail'}.mp4"
        if fr:
            iio.mimwrite(os.path.join(self.out, name), fr, fps=15, codec="libx264", quality=7, macro_block_size=8)
        info = {"tag": self.tag, "env": r, "ok": bool(res["ok"]), "t": res["t"], "min_gap_mm": round(epmin * 1000, 1),
                "contact": epmin < 0, "file": name, "frames": len(fr)}
        with open(os.path.join(self.out, "index.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")
        print("V4R_CLIP " + json.dumps(info), flush=True)
        if len(self.done) >= self.n:
            print("V4R_VIDEO done", flush=True)
            os._exit(0)


def install_v4res() -> list[str]:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.models.mlp_model import MLPModel

    from . import oracle_cup_basket_v4 as O
    from . import wx_student

    wx_student.register()
    model_init = MLPModel.__init__

    def init(self, *args, **kwargs):  # residual 0 / rate 1 at the start
        model_init(self, *args, **kwargs)
        if self.distribution is not None:
            last = [m for m in self.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    MLPModel.__init__ = init
    inner_obs, inner_step = RslRlVecEnvWrapper.get_observations, RslRlVecEnvWrapper.step
    st: dict = {}
    if os.environ.get("V4R_FAST_ENV", "1") == "1":
        # 11/24 profile (512 envs, oracle in workers): the env's own success term (CupBasketProgress.update; V4 judges
        # episodes itself and BITIDY_NO_SUCCESS_END zeroes it anyway) took 57 % of the main process and its own
        # observations (replaced by build() below) 15 %. Skip both; cache the per-call geometry tensors.
        from . import cup_basket_env_cfg as T

        _geo, _geo_orig = {}, T._geo_t
        T._geo_t = lambda dev: _geo.setdefault(str(dev), _geo_orig(dev))  # noqa: E731
        T.cup_basket_success.__call__ = lambda self, env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def setup(env):
        if "S" in st:
            return
        if os.environ.get("V4R_FAST_ENV", "1") == "1":
            om, cache = env.observation_manager, {}
            om_compute = om.compute

            def compute(*a, **k):  # the env observation is overwritten by build(): compute it once
                if "o" not in cache:
                    cache["o"] = om_compute(*a, **k)
                return cache["o"]

            om.compute = compute
        S = make_script_class()(env)
        st["S"], st["cap"], st["lag"] = S, Capsules(env, S.robots), PIDLagrangian()
        n = env.num_envs
        st["base"] = torch.nan_to_num(S.act()).clamp(-1, 1)
        st["epmin"] = torch.full((n,), 9.0, device=env.device)
        st["epcost"] = torch.zeros(n, device=env.device)
        st["cost_acc"], st["cost_n"], st["log"], st["t0"], st["steps"] = 0.0, 0, [], time.time(), 0
        st["rate_acc"] = 0.0
        st["ff"] = None
        if FEAT in ("d4p", "d4cv"):  # flowcoll D4RT emulation (real OpenD4RT residual bank) + learned prior, D435 view
            if FEAT == "d4cv":
                os.environ["FLOW_PRIOR_OFF"] = "1"
            from flowcoll.features import FlowFeatures

            ff = FlowFeatures(env, "d4rttok")
            cap = st["cap"]
            ff.chain = {"robot_left": cap.pairs[0], "robot_right": cap.pairs[1]}
            ff.rad = {"robot_left": cap.rads[0], "robot_right": cap.rads[1]}
            st["ff"] = ff
            if VIDEO or ZONE:  # keep the last D4RT tracks (anchor, predicted displacement, tracked) for the overlay
                d4_orig = ff._d4rt

                def d4(allp, d4_orig=d4_orig):
                    out = d4_orig(allp)
                    st["d4"] = (out[0].detach(), out[1].detach(), out[2].detach())
                    return out

                ff._d4rt = d4
            if ZONE:
                sm = ff.samples
                st["zone_rp"] = [cap.rads[a].repeat_interleave(sm) for a in range(2)]
                st["zone_ro"] = [torch.tensor(_zone_geom(S.kin[s], s)[2], device=env.device) for s in O.SIDES]
                st["zone_shift"] = torch.tensor([0.0, float(S.DY), float(O.T.TABLE_TOP)], device=env.device)
                print(f"V4R_ZONE on rates={ZONE_RATES} K={ZONE_K} dz={ZONE_DZ} yield={ZONE_YIELD} sig={ZONE_SIG} "
                      f"up={ZONE_UP} pts/arm={st['zone_rp'][0].numel()}", flush=True)
            print(f"V4R_D4RT mode={FEAT} dim={ff.dim} eye={os.environ.get('FLOW_EYE')} look={os.environ.get('FLOW_LOOK')}", flush=True)

    def build(env):
        S, dev = st["S"], env.device
        n = env.num_envs
        org = env.scene.env_origins
        Sn = S.snap
        per = []
        for a, s in enumerate(O.SIDES):
            x = torch.tensor(Sn["x"][s], device=dev, dtype=torch.float32)  # (n,6) joints + slide (MuJoCo convention)
            g = torch.tensor(Sn["grip"][s], device=dev, dtype=torch.float32).view(n, 1)
            qd = _t(S.robots[a].data.joint_vel)[:, S.jid[a]]
            gp = _t(S.robots[a].data.body_pos_w)[:, S.bid_grip[a]] - org
            inf = S.info[:, a]
            cmd = np.ascontiguousarray(inf[:, :7])
            si = inf[:, 7].astype(np.int64)
            stage = np.zeros((n, len(STAGES)), np.float32)
            on = (si >= 0) & S.alive
            stage[np.nonzero(on)[0], si[on]] = 1.0
            task = np.ascontiguousarray(inf[:, 8:16])
            per += [x, g, qd, torch.tensor(cmd, device=dev), torch.tensor(stage, device=dev), gp,
                    torch.tensor(task, device=dev)]
        obs = torch.cat(per + [st["base"]], -1)
        clr, cmin, ttc = st["cap"].features()
        st["clr"] = clr
        st["cmin"] = cmin
        f = torch.stack((clr.clamp(-0.1, 0.5), cmin.clamp(-0.1, 0.5), ttc), -1)
        if st.get("ff") is not None:
            pol = torch.cat((obs, st["ff"]()[0]), -1)
        else:
            pol = torch.cat((obs, f), -1) if FEAT == "pred" else obs
        crit = torch.cat((obs, f), -1)
        return torch.nan_to_num(pol), torch.nan_to_num(crit)

    def put(obs, pol, crit):
        obs["policy"] = pol
        if "critic" in obs.keys():
            obs["critic"] = crit
        return obs

    def get_observations(self):
        env = self.unwrapped
        setup(env)
        return put(inner_obs(self), *build(env))

    def step(self, actions):
        env = self.unwrapped
        setup(env)
        S, dev = st["S"], env.device
        a = torch.nan_to_num(actions).clamp(-3.0, 3.0)
        if ZERO:
            a = torch.zeros_like(a)
        # the base action for this step was computed at the end of the previous step with the PREVIOUS rate; the rate
        # chosen now applies to the plan clock of the next oracle step
        S.rate[:] = (1.0 + RATE * a[:, [5, 11]]).clamp(0.0, RATE_MAX).cpu().numpy()
        if SCHED:
            S.rate[:] = S.srate
        if ZONE:
            zr = zone_rates(st, S, env)
            if zr is not None:
                S.rate[:] = zr
        st["rate_acc"] += float(S.rate.mean())
        jm = torch.ones(12, device=dev)
        jm[[5, 11]] = 0.0
        executed = (st["base"] + JSCALE * jm * a).clamp(-1.0, 1.0)
        executed[:, [5, 11]] = st["base"][:, [5, 11]]
        obs, _, dones, extras = inner_step(self, executed)
        dt0 = dones.dtype
        dones = dones.clone().bool()
        S.task_rew[:] = 0.0
        S.finished = []
        drop = dones.nonzero().squeeze(-1)
        if len(drop):
            S.reset(drop)  # vessel off the table: the oracle judges (-> S.finished) + restarts these envs
        st["base"] = torch.nan_to_num(S.act()).clamp(-1, 1)  # judges finished episodes, starts new ones, credits tasks
        pol, crit = build(env)
        clr, cmin = st["clr"], st["cmin"]
        fin = {rr for rr, _ in S.finished}
        active = torch.tensor([bool(S.alive[r]) or r in fin for r in range(env.num_envs)], device=dev)
        cost = (clr < DSAFE).float() * active
        mv = [(_t(S.robots[k].data.joint_vel)[:, S.jid[k]].norm(dim=-1) > MOVE_V) & active for k in range(2)]
        st["mv_both"] = st.get("mv_both", 0) + int((mv[0] & mv[1]).sum())
        st["mv_any"] = st.get("mv_any", 0) + int((mv[0] | mv[1]).sum())
        st["mv_act"] = st.get("mv_act", 0) + int(active.sum())
        st["slow"] = st.get("slow", 0) + int(((torch.as_tensor(S.rate, device=dev) < 0.5).any(1) & active).sum())
        if "ep_mv" not in st:
            st["ep_mv"] = torch.zeros((env.num_envs, 4), device=dev)  # both moving, any moving, active steps, rate sum
            st["ep_k"] = np.zeros(env.num_envs, np.int64)
            st["eplog"] = os.path.join(os.environ.get("V4_OUT", "."), "episodes.jsonl")
            os.makedirs(os.path.dirname(st["eplog"]), exist_ok=True)
        st["ep_mv"] += torch.stack(((mv[0] & mv[1]).float(), (mv[0] | mv[1]).float(), active.float(),
                                    torch.as_tensor(S.rate, device=dev).mean(1) * active), 1)
        st["epmin"] = torch.minimum(st["epmin"], torch.where(active, clr, torch.full_like(clr, 9.0)))
        st["epcost"] += cost
        rew = torch.tensor(S.task_rew, device=dev)
        rew -= W_TIME * active.float()
        rew -= W_SHAPE * active.float() * ((D0 - clr).clamp_min(0) / D0 + 0.5 * (D0 - cmin).clamp_min(0) / D0)
        rew -= st["lag"].lam * cost
        st["cost_acc"] += float(cost.sum())
        st["cost_n"] += int(active.sum())
        st["steps"] += 1
        if st["steps"] % 24 == 0 and st["cost_n"]:
            st["lag"].update(st["cost_acc"] / st["cost_n"])
            st["cost_acc"], st["cost_n"] = 0.0, 0
        if TRACE and "ep_k" in st:  # per-step timeline of chosen envs (first episode): stage / rate / moving per arm
            with open(os.path.join(os.environ.get("V4_OUT", "."), "trace.jsonl"), "a", encoding="utf-8") as fh:
                for r in TRACE:
                    if r < env.num_envs and st["ep_k"][r] == 0 and bool(active[r]):
                        vel = [float(_t(S.robots[k].data.joint_vel)[r, S.jid[k]].norm()) for k in range(2)]
                        fh.write(json.dumps({"r": r, "t": round(float(S.info[r, 0, 15]) * 60.0, 3),
                                             "st": [STAGES[int(x)] if x >= 0 else "?" for x in S.info[r, :, 7]],
                                             "rate": [round(float(x), 2) for x in S.rate[r]],
                                             "v": [round(x, 3) for x in vel], "clr": round(float(clr[r]), 4),
                                             "k": [round(float(x), 2) for x in S.info[r, :, 14]]}) + "\n")
        if VIDEO:
            if "rec" not in st:
                st["rec"] = Recorder(env)
            st["rec"].step(env, S, st)
        if st.get("ff") is not None and S.finished:  # new episode: restart the track windows of these envs
            st["ff"].reset(torch.tensor([r for r, _ in S.finished], device=dev, dtype=torch.long))
        for r, res in S.finished:
            dones[r] = True
            ok = bool(res["ok"])
            rew[r] += BONUS * ok
            n_ok = sum(sum(v["ok"]) for v in res["arms"].values())
            n_t = sum(len(v["ok"]) for v in res["arms"].values())
            st["log"].append((ok, res["t"], n_ok, n_t, float(st["epmin"][r]), float(st["epcost"][r])))
            if VIDEO:
                st["rec"].finish(r, res, float(st["epmin"][r]))
            e = st["ep_mv"][r].tolist()
            with open(st["eplog"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"r": r, "k": int(st["ep_k"][r]), "ok": ok, "t": res["t"], "n_ok": n_ok, "n_t": n_t,
                                     "minclr": round(float(st["epmin"][r]), 4), "both": round(e[0] / max(e[2], 1), 3),
                                     "par": round(e[0] / max(e[1], 1), 3), "rate": round(e[3] / max(e[2], 1), 3),
                                     "t_arm": {s_: v.get("t_done") for s_, v in res["arms"].items()},
                                     "fail": {s_: v.get("fail") for s_, v in res["arms"].items()},
                                     "z": [[round(v, 3) for v in a_] for a_ in st["zdbg"][r].tolist()] if "zdbg" in st else None,
                                     "zblk": st["zblk"][r].tolist() if "zblk" in st else None,
                                     "sched": res.get("sched"),
                                     "gate": [round(sum(g.get("wait", 0.0) for g in (res.get("diag") or {}).get("gate", [])), 2),
                                              sum(1 for g in (res.get("diag") or {}).get("gate", []) if g.get("wait", 0.0) > 0.1)]}) + "\n")
            st["ep_k"][r] += 1
            st["ep_mv"][r] = 0.0
            st["epmin"][r], st["epcost"][r] = 9.0, 0.0
        if len(st["log"]) >= LOG_EVERY:
            L = np.array(st["log"], dtype=np.float64)
            ok = L[:, 0] > 0
            line = {"eps": len(L), "succ": round(ok.mean(), 4), "task": round(L[:, 2].sum() / max(L[:, 3].sum(), 1), 4),
                    "t_ok_mean": round(L[ok, 1].mean(), 2) if ok.any() else None,
                    "t_ok_med": round(float(np.median(L[ok, 1])), 2) if ok.any() else None,
                    "contact_ep": round((L[:, 4] < 0).mean(), 4), "near2_ep": round((L[:, 4] < DSAFE).mean(), 4),
                    "minclr_p10": round(float(np.percentile(L[:, 4], 10)), 4), "lam": round(st["lag"].lam, 3),
                    "rate": round(st["rate_acc"] / st["steps"], 3), "steps": st["steps"],
                    "wall": round(time.time() - st["t0"], 1), "feat": FEAT, "zero": ZERO, "zone": ZONE,
                    "both_mv": round(st.get("mv_both", 0) / max(st.get("mv_act", 0), 1), 3),
                    "par": round(st.get("mv_both", 0) / max(st.get("mv_any", 0), 1), 3),
                    "slow": round(st.get("slow", 0) / max(st.get("mv_act", 0), 1), 3)}
            st["mv_both"] = st["mv_any"] = st["mv_act"] = st["slow"] = 0
            print("V4R " + json.dumps(line), flush=True)
            st["log"] = []
        extras = dict(extras) if extras is not None else {}
        return put(obs, pol, crit), torch.nan_to_num(rew), dones.to(dt0), extras

    RslRlVecEnvWrapper.get_observations = get_observations
    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]
