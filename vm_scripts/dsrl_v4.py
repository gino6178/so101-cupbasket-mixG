"""dsrl_v4.py (12/3): DSRL (Wagenmaker et al., CoRL 2025) on our frozen pi0.5 (mixH) in the V4 Isaac sim.

The RL agent is the reference implementation's PixelSACLearner (github.com/nakamotoo/dsrl_pi0, jaxrl2, MIT) with its
LIBERO hyper-parameters; this file is only the glue to our stack:

    Isaac sim (V4_RL=1, lockstep queries of all rows every V4_POL_K steps)  --TCP-->  this proxy  --TCP-->  serve_batch.py
                                                                           (SAC picks the 32-d flow noise per env and chunk)

One RL transition = one executed chunk (as in the reference): observation = 64 x 64 top + both wrist images (9 channels)
+ the 14-d joint state, action = one 32-d noise vector repeated over the action horizon, reward -1 per query and 0 on the
query in which the episode succeeded (terminal), discount = 0.999 ** K. The last transition of an episode that ends
without success (60 s limit) is dropped (the sim has already reset the row, so there is no valid next observation).

    train:  python dsrl_v4.py --mode train --sim-ports 8210,8211,8212,8213 --servers 127.0.0.1:8110,... --out ~/dsrl/d1
    eval :  python dsrl_v4.py --mode eval  --load ~/dsrl/d1/ckpt_last.pkl ...   (actor mode, no learning, any batch size)
"""
import argparse
import json
import os
import pickle
import socket
import struct
import sys
import threading
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="train", choices=("train", "eval"))
ap.add_argument("--sim-ports", default="8210,8211,8212,8213")
ap.add_argument("--servers", default="127.0.0.1:8110,127.0.0.1:8111,127.0.0.1:8112,127.0.0.1:8113")
ap.add_argument("--out", default=os.path.expanduser("~/dsrl/run"))
ap.add_argument("--load", default="")
ap.add_argument("--ref", default=os.path.expanduser("~/ext/dsrl_pi0"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--k", type=int, default=10, help="control steps executed per query (V4_POL_K)")
ap.add_argument("--img", type=int, default=64)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--utd", type=float, default=2.0, help="gradient steps per collected transition")
ap.add_argument("--start", type=int, default=5000, help="transitions with N(0,1) noise before the updates start")
ap.add_argument("--capacity", type=int, default=600000)
ap.add_argument("--max-updates", type=int, default=10 ** 9)
ap.add_argument("--save-every", type=int, default=20000)
ap.add_argument("--stochastic-eval", type=int, default=0)
ap.add_argument("--rand-mode", default="coef", choices=("coef", "none"),
                help="noise before the updates start: one N(0,1) vector repeated over the horizon (reference), a full N(0,1) chunk, or the server's own noise")
ap.add_argument("--horizon", type=int, default=30)
ap.add_argument("--modes", type=int, default=8, help="DCT modes over the horizon that the agent controls")
ap.add_argument("--adims", type=int, default=14, help="leading noise dims that the agent controls (the robot's action dims)")
ap.add_argument("--critic-red", default="min", choices=("min", "mean"), help="mean (reference) over-estimated here: Q -5 vs returns -40..-80, success .86 -> .43")
ap.add_argument("--num-qs", type=int, default=10)
ap.add_argument("--residual", type=int, default=1, help="1: the agent adds a bounded offset to the i.i.d. noise coefficients (LP-DS style); 0: it replaces them (DSRL)")
ap.add_argument("--disc", type=float, default=0.997, help="discount per query")
ap.add_argument("--mag", type=float, default=1.5, help="bound of the controlled coefficients (N(0,1) is the base policy)")
A = ap.parse_args()

sys.path.insert(0, A.ref)
import gymnasium  # noqa: E402

sys.modules.setdefault("gym", gymnasium)  # jaxrl2.data imports gym only for the spaces of its own replay buffer
sys.modules.setdefault("gym.spaces", gymnasium.spaces)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax.core import frozen_dict  # noqa: E402
from PIL import Image  # noqa: E402

from jaxrl2.agents.common import eval_actions_jit, sample_actions_jit  # noqa: E402
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner  # noqa: E402

NOISE_D, STATE_D, NCAM = 32, 14, 3
# 12/3: our pi0.5 breaks when one noise vector is tiled over the horizon as in the reference (0/16 episodes; the tiled
# vector has 30x the variance the model saw in the temporal-mean direction). In-distribution equivalent: the agent sets
# the coefficients w of the first --modes orthonormal DCT modes over the horizon for the first --adims noise dims (the
# robot's real action dims; steer2.py: the padding dims 14-31 move the action 6 %), everything else stays i.i.d. N(0,1).
# w ~ N(0, I) reproduces the base policy exactly; |w| ~ 2 already flips gripper decisions and moves joints ~0.03 rad.
ACT_D = A.modes * A.adims
np_rng = np.random.default_rng(A.seed + 2)
RNG_LOCK = threading.Lock()
_t = (np.arange(A.horizon) + 0.5) / A.horizon
PB = np.stack([np.ones(A.horizon) / np.sqrt(A.horizon)] + [np.sqrt(2.0 / A.horizon) * np.cos(np.pi * k * _t) for k in range(1, A.modes)], 0)


def compose(w):
    """w [B, ACT_D] -> flow noise [B, horizon, 32]."""
    B = len(w)
    with RNG_LOCK:
        eps = np_rng.standard_normal((B, A.horizon, NOISE_D))
    sub = eps[..., :A.adims]
    low = np.einsum("mh,bmd->bhd", PB, w.reshape(B, A.modes, A.adims))
    if A.residual:  # 12/3: replacing the coefficients removed their variance and the policy degraded with it (N(0,1) .84,
        # SAC sampling at std .7 -> .77, deterministic actor -> .60 on the 320 set); keep the Gaussian, add an offset
        eps[..., :A.adims] = sub + low
    else:
        eps[..., :A.adims] = sub - np.einsum("mh,bmd->bhd", PB, np.einsum("mh,bhd->bmd", PB, sub)) + low
    return eps.astype(np.float32)
DISC = A.disc
os.makedirs(A.out, exist_ok=True)
LOG = open(os.path.join(A.out, f"{A.mode}.log"), "a", buffering=1)


def log(*a):
    s = time.strftime("%H:%M:%S ", time.gmtime()) + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


# ---------------------------------------------------------------- wire protocol (same as serve_batch.py)
def _recv_n(c, n):
    buf = bytearray()
    while len(buf) < n:
        b = c.recv(min(n - len(buf), 1 << 22))
        if not b:
            return None
        buf += b
    return bytes(buf)


def recv_msg(c):
    hdr = _recv_n(c, 8)
    if hdr is None:
        return None
    (n,) = struct.unpack("<Q", hdr)
    return pickle.loads(_recv_n(c, n))


def send_msg(c, obj):
    b = pickle.dumps(obj, protocol=4)
    c.sendall(struct.pack("<Q", len(b)) + b)


# ---------------------------------------------------------------- agent (reference hyper-parameters, launch_train_sim.py)
sample_obs = {"pixels": np.zeros((1, A.img, A.img, 3 * NCAM, 1), np.uint8), "state": np.zeros((1, STATE_D, 1), np.float32)}
sample_act = np.zeros((1, 1, ACT_D), np.float32)
agent = PixelSACLearner(A.seed, sample_obs, sample_act, actor_lr=1e-4, critic_lr=3e-4, temp_lr=3e-4,
                        hidden_dims=(128, 128, 128), cnn_features=(32, 32, 32, 32), cnn_strides=(2, 1, 1, 1),
                        cnn_padding="VALID", latent_dim=50, discount=0.999, tau=0.005, critic_reduction=A.critic_red,
                        dropout_rate=0.0, aug_next=1, use_bottleneck=True, encoder_type="small", encoder_norm="group",
                        use_spatial_softmax=True, softmax_temperature=-1, target_entropy="auto", num_qs=A.num_qs,
                        action_magnitude=A.mag, num_cameras=NCAM)
ST = {"updates": 0, "added": 0, "episodes": 0, "succ": 0, "t_succ": 0.0, "queries": 0, "t0": time.time()}
if A.load:
    d = pickle.load(open(A.load, "rb"))
    agent._actor = agent._actor.replace(params=d["actor"])
    agent._critic = agent._critic.replace(params=d["critic"])
    agent._target_critic_params = d["target"]
    agent._temp = agent._temp.replace(params=d["temp"])
    ST["updates"] = int(d.get("updates", 0))
    log("loaded", A.load, "updates", ST["updates"])
ACT_LOCK = threading.Lock()
act_rng = jax.random.PRNGKey(A.seed + 1)


def save(name):
    d = {"actor": jax.device_get(agent._actor.params), "critic": jax.device_get(agent._critic.params),
         "target": jax.device_get(agent._target_critic_params), "temp": jax.device_get(agent._temp.params),
         "updates": ST["updates"], "added": ST["added"]}
    p = os.path.join(A.out, name)
    pickle.dump(d, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- replay buffer (numpy ring, same batch layout as jaxrl2's)
class Buf:
    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        self.pix = np.zeros((cap, A.img, A.img, 3 * NCAM), np.uint8)
        self.npix = np.zeros((cap, A.img, A.img, 3 * NCAM), np.uint8)
        self.st = np.zeros((cap, STATE_D), np.float32)
        self.nst = np.zeros((cap, STATE_D), np.float32)
        self.act = np.zeros((cap, ACT_D), np.float32)
        self.rew = np.zeros(cap, np.float32)
        self.mask = np.zeros(cap, np.float32)
        self.lock = threading.Lock()

    def add(self, pix, st, act, rew, mask, npix, nst):
        with self.lock:
            i = self.i
            self.pix[i], self.st[i], self.act[i], self.rew[i], self.mask[i], self.npix[i], self.nst[i] = pix, st, act, rew, mask, npix, nst
            self.i = (i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b):
        with self.lock:
            ix = np_rng.integers(0, self.n, b)
            return frozen_dict.freeze({
                "observations": {"pixels": self.pix[ix][..., None], "state": self.st[ix][..., None]},
                "next_observations": {"pixels": self.npix[ix][..., None], "state": self.nst[ix][..., None]},
                "actions": self.act[ix][:, None, :], "rewards": self.rew[ix], "masks": self.mask[ix],
                "discount": np.full(b, DISC, np.float32)})


BUF = Buf(A.capacity) if A.mode == "train" else None


def pixels(req):
    """[B,180,320,3] top + [B,168,224,3] wrists -> [B, img, img, 9] uint8."""
    B = len(req["prompt"])
    out = np.zeros((B, A.img, A.img, 3 * NCAM), np.uint8)
    for j, k in enumerate(("top", "wrist_left", "wrist_right")):
        for b in range(B):
            out[b, :, :, 3 * j:3 * j + 3] = np.asarray(Image.fromarray(np.ascontiguousarray(req[k][b])).resize((A.img, A.img), Image.BILINEAR))
    return out


def choose_noise(pix, st):
    """SAC actor -> coefficients [B, ACT_D]. Before the updates start: N(0,1) = the base policy's own noise distribution."""
    global act_rng
    B = len(pix)
    if A.mode == "train" and ST["added"] < A.start and not A.load:
        if A.rand_mode == "none":
            return None
        with RNG_LOCK:
            if A.residual:
                return np_rng.uniform(-A.mag, A.mag, (B, ACT_D)).astype(np.float32)
            return np_rng.standard_normal((B, ACT_D)).astype(np.float32)
    pad = 16 - B if B < 16 else 0  # fixed batch for the jit
    if pad:
        pix = np.concatenate([pix, np.repeat(pix[-1:], pad, 0)], 0)
        st = np.concatenate([st, np.repeat(st[-1:], pad, 0)], 0)
    obs = {"pixels": pix[..., None], "state": st[..., None]}
    with ACT_LOCK:
        actor = agent._actor
        if A.mode == "eval" and not A.stochastic_eval:
            w = eval_actions_jit(actor.apply_fn, actor.params, obs, None)
        else:
            act_rng, w = sample_actions_jit(act_rng, actor.apply_fn, actor.params, obs, None)
    return np.asarray(w, np.float32).reshape(len(pix), ACT_D)[:B]


# ---------------------------------------------------------------- one sim connection
def serve(port, server):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    host, sp = server.split(":")
    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        up = socket.create_connection((host, int(sp)))
        up.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        log(f"sim connected on {port} -> {server}")
        prev = {}  # row -> (pix, state, noise) of the query whose chunk is being executed
        try:
            while True:
                req = recv_msg(conn)
                if req is None:
                    break
                if "ping" in req:
                    send_msg(up, req)
                    rep = recv_msg(up)
                    rep["dsrl"] = A.mode
                    send_msg(conn, rep)
                    continue
                B = len(req["prompt"])
                rows = list(req.get("rows", range(B)))
                nq = locals().get("nq", 0) + 1
                if os.environ.get("DSRL_DUMP") and nq == int(os.environ.get("DSRL_DUMP_AT", "70")):
                    pickle.dump({k: req[k] for k in ("top", "wrist_left", "wrist_right", "state", "prompt")}, open(os.environ["DSRL_DUMP"], "wb"))
                    log("dumped request", nq)
                pix = pixels(req)
                st = np.asarray(req["state"], np.float32)
                ended = {int(r): (bool(ok), float(t)) for r, _ep, ok, t in req.get("events", [])}
                if A.mode == "train":
                    for j, r in enumerate(rows):
                        p = prev.get(r)
                        if r in ended:
                            ok, t = ended[r]
                            ST["episodes"] += 1
                            ST["succ"] += ok
                            ST["t_succ"] += t if ok else 0.0
                            if p is not None and ok:  # success: reward 0, terminal
                                BUF.add(p[0], p[1], p[2], 0.0, 0.0, p[0], p[1])
                                ST["added"] += 1
                        elif p is not None:
                            BUF.add(p[0], p[1], p[2], -1.0, 1.0, pix[j], st[j])
                            ST["added"] += 1
                else:
                    for r, (ok, t) in ended.items():
                        ST["episodes"] += 1
                        ST["succ"] += ok
                        ST["t_succ"] += t if ok else 0.0
                w = choose_noise(pix, st)
                fwd = {k: req[k] for k in ("top", "wrist_left", "wrist_right", "state", "prompt")}
                if w is not None:
                    fwd["noise"] = compose(w)
                wa = np.zeros((B, ACT_D), np.float32) if w is None else w
                send_msg(up, fwd)
                rep = recv_msg(up)
                send_msg(conn, {"actions": rep["actions"], "infer_ms": rep.get("infer_ms", 0.0), "total_ms": rep.get("total_ms", 0.0)})
                for j, r in enumerate(rows):
                    prev[r] = (pix[j], st[j], wa[j])
                ST["queries"] += B
        except (ConnectionError, OSError) as ex:
            log("connection error", port, ex)
        finally:
            conn.close()
            up.close()
            log("sim disconnected", port)


# ---------------------------------------------------------------- learner
def learner():
    info, last_log, last_save = {}, time.time(), ST["updates"]
    while ST["updates"] < A.max_updates:
        want = int(A.utd * max(0, ST["added"] - A.start))
        if BUF.n < A.start or ST["updates"] - UPD0 >= want:
            time.sleep(0.05)
        else:
            info = agent.update(BUF.sample(A.batch))
            ST["updates"] += 1
        if time.time() - last_log > 120:
            last_log = time.time()
            i = {k: float(np.asarray(v).mean()) for k, v in info.items()} if info else {}
            ep = max(ST["episodes"], 1)
            log(json.dumps({"updates": ST["updates"], "added": ST["added"], "buf": BUF.n, "episodes": ST["episodes"],
                            "succ": round(ST["succ"] / ep, 3), "t_succ": round(ST["t_succ"] / max(ST["succ"], 1), 1),
                            "q_per_s": round(ST["queries"] / (time.time() - ST["t0"]), 1),
                            **{k: round(i[k], 4) for k in ("q", "critic_loss", "actor_loss", "entropy", "temperature", "next_actions_std") if k in i}}))
            W.append((ST["episodes"], ST["succ"], ST["t_succ"]))
            if len(W) > 15:  # success over the last ~30 min
                e0, s0, t0 = W[-16]
                if ST["episodes"] > e0:
                    log(f"window: episodes {ST['episodes'] - e0} succ {(ST['succ'] - s0) / (ST['episodes'] - e0):.3f} t_succ {(ST['t_succ'] - t0) / max(ST['succ'] - s0, 1):.1f}")
        if ST["updates"] - last_save >= A.save_every:
            last_save = ST["updates"]
            save("ckpt_last.pkl")
            save(f"ckpt_{ST['updates']}.pkl")


UPD0, W = ST["updates"], []
ports = [int(p) for p in A.sim_ports.split(",") if p]
servers = [s for s in A.servers.split(",") if s]
for p, s in zip(ports, servers):
    threading.Thread(target=serve, args=(p, s), daemon=True).start()
log(f"DSRL_READY mode {A.mode} ports {ports} disc {DISC:.4f} utd {A.utd} start {A.start} jax {jax.devices()}")
if A.mode == "train":
    learner()
else:
    while True:
        time.sleep(60)
        ep = max(ST["episodes"], 1)
        log(json.dumps({"episodes": ST["episodes"], "succ": round(ST["succ"] / ep, 3), "t_succ": round(ST["t_succ"] / max(ST["succ"], 1), 1)}))
