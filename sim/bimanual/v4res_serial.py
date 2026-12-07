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
DSAFE = _f("V4R_DSAFE", 0.02)
RAD = _f("V4R_RAD", 0.03)
HOR = _f("V4R_HOR", 0.5)
W_TIME = _f("V4R_WTIME", 1.0 / 900.0)
W_SHAPE = _f("V4R_WSHAPE", 0.5)
D0 = _f("V4R_D0", 0.05)
BONUS = _f("V4R_BONUS", 1.0)
BUDGET = _f("V4R_BUDGET", 0.001)
ZERO = os.environ.get("V4R_ZERO", "0") == "1"
LOG_EVERY = int(_f("V4R_LOG", 64))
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
                    if arm.plan is not None and self.rate[r, a] < 1.0:
                        arm.t0 += (1.0 - float(self.rate[r, a])) * O.CTRL_DT
            out = super().act()
            for r in range(self.n):
                if self.eps[r] is not None:
                    self._credit(r, self.eps[r])
            return out

    return TrainScript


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

    def setup(env):
        if "S" in st:
            return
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
            cmd = np.zeros((n, 7), np.float32)
            stage = np.zeros((n, len(STAGES)), np.float32)
            task = np.zeros((n, 8), np.float32)
            for r in range(n):
                ep = S.eps[r]
                if ep is None:
                    continue
                arm = ep.arms[s]
                cmd[r] = np.r_[arm.q_cmd, arm.slide_cmd, arm.grip_cmd]
                if arm.stage in STAGES:
                    stage[r, STAGES.index(arm.stage)] = 1.0
                if arm.k < len(arm.tasks):
                    i, j = arm.tasks[arm.k]
                    c, _ = ep.vessel(i)
                    bx, by, _ = ep.baskets[j]
                    task[r, :3] = c
                    task[r, 3:5] = (bx, by)
                    task[r, 5] = 1.0
                task[r, 6] = arm.k / max(len(arm.tasks), 1)
                task[r, 7] = ep.t / 60.0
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
        S.rate[:] = (1.0 + RATE * a[:, [5, 11]]).clamp(0.0, 1.0).cpu().numpy()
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
        active = torch.tensor([S.eps[r] is not None or r in fin for r in range(env.num_envs)], device=dev)
        cost = (clr < DSAFE).float() * active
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
        if st.get("ff") is not None and S.finished:  # new episode: restart the track windows of these envs
            st["ff"].reset(torch.tensor([r for r, _ in S.finished], device=dev, dtype=torch.long))
        for r, res in S.finished:
            dones[r] = True
            ok = bool(res["ok"])
            rew[r] += BONUS * ok
            n_ok = sum(sum(v["ok"]) for v in res["arms"].values())
            n_t = sum(len(v["ok"]) for v in res["arms"].values())
            st["log"].append((ok, res["t"], n_ok, n_t, float(st["epmin"][r]), float(st["epcost"][r])))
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
                    "wall": round(time.time() - st["t0"], 1), "feat": FEAT, "zero": ZERO}
            print("V4R " + json.dumps(line), flush=True)
            st["log"] = []
        extras = dict(extras) if extras is not None else {}
        return put(obs, pol, crit), torch.nan_to_num(rew), dones.to(dt0), extras

    RslRlVecEnvWrapper.get_observations = get_observations
    RslRlVecEnvWrapper.step = step
    return sys.argv[1:]
