"""Batched pi0.5 policy server for closed-loop sim eval (runs in the openpi env, e.g. WSL ~/openpi).

    cd ~/openpi && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 \
        uv run python /mnt/d/work/so101-cupbasket-handoff/sim/vla/serve_batch.py \
        --config pi05_so101_cupbasket --dir /mnt/e/so101_vla/checkpoints --port 8001

Same policy as openpi's scripts/serve_policy.py (create_trained_policy: the same input / output transforms, norm stats
from the checkpoint, bf16 params), but one request may carry a whole batch of envs, and the model runs them in one
call (the per-sample transforms run on CPU, then the batch is padded to a fixed bucket size so JAX compiles once per
bucket). Protocol (no extra dependencies on the Isaac side): plain TCP, each message = 8-byte little-endian length +
pickle. Request {"top": [B,180,320,3] u8, "wrist_left": [B,168,224,3] u8, "wrist_right": [B,168,224,3] u8,
"state": [B,12|14] f32, "prompt": list[str] (B)} -> reply {"actions": [B,30,12|14] f32 absolute joint targets (14 = + the
two slide rails, --config pi05_so101_cupbasket_slide),
"infer_ms": model time, "total_ms": server time}. A request {"ping": 1} returns the metadata.
"""

import argparse
import logging
import pickle
import socket
import struct
import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.policies import policy_config
from openpi.training import config as _config

BUCKETS = (1, 2, 4, 8, 16, 32, 64)


def recv_msg(c):
    hdr = _recv_n(c, 8)
    if hdr is None:
        return None
    (n,) = struct.unpack("<Q", hdr)
    return pickle.loads(_recv_n(c, n))


def _recv_n(c, n):
    buf = bytearray()
    while len(buf) < n:
        b = c.recv(min(n - len(buf), 1 << 22))
        if not b:
            return None
        buf += b
    return bytes(buf)


def send_msg(c, obj):
    b = pickle.dumps(obj, protocol=4)
    c.sendall(struct.pack("<Q", len(b)) + b)


class Batched:
    def __init__(self, pol, max_batch):
        self.pol = pol
        self.max_batch = max_batch
        self.rng = jax.random.key(0)

    def infer(self, req):
        B = len(req["prompt"])
        outs, t_model = [], 0.0
        for s in range(0, B, self.max_batch):
            e = min(B, s + self.max_batch)
            ins = []
            for i in range(s, e):
                obs = {"images": {"top": req["top"][i], "wrist_left": req["wrist_left"][i],
                                  "wrist_right": req["wrist_right"][i]},
                       "state": np.asarray(req["state"][i], np.float32), "prompt": req["prompt"][i]}
                ins.append(self.pol._input_transform(obs))
            nb = e - s
            bucket = next(b for b in BUCKETS if b >= nb) if nb <= BUCKETS[-1] else nb
            ins += [ins[-1]] * (bucket - nb)
            batch = jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *ins)
            self.rng, r = jax.random.split(self.rng)
            t = time.monotonic()
            kw = {}
            if req.get("noise") is not None:  # nvcomp-dsrl: the caller chooses the sampler's initial noise
                nz = np.asarray(req["noise"], np.float32)[s:e]
                H_, D_ = int(self.pol._model.action_horizon), int(self.pol._model.action_dim)
                if nz.ndim == 2:
                    nz = np.repeat(nz[:, None, :], H_, axis=1)
                assert nz.shape[1:] == (H_, D_), (nz.shape, H_, D_)
                nz = np.concatenate([nz] + [nz[-1:]] * (bucket - nb), 0)
                kw["noise"] = jnp.asarray(nz)
            act = np.asarray(self.pol._sample_actions(r, _model.Observation.from_dict(batch), **kw))
            t_model += time.monotonic() - t
            st = np.asarray(batch["state"])
            for i in range(nb):
                o = self.pol._output_transform({"state": st[i], "actions": act[i]})
                outs.append(np.asarray(o["actions"], np.float32))
        return np.stack(outs), 1000 * t_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="pi05_so101_cupbasket")
    ap.add_argument("--dir", default="/mnt/e/so101_vla/checkpoints")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--warmup", default="1,16")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    print("jax devices:", jax.devices(), flush=True)
    t = time.time()
    cfg = _config.get_config(a.config)
    dim = 14 if getattr(cfg.data, "slide", False) else 12  # pi05_so101_cupbasket_slide: 12 joints + 2 slide rails
    pol = policy_config.create_trained_policy(cfg, a.dir)
    print(f"policy loaded in {time.time() - t:.0f} s", flush=True)
    srv = Batched(pol, a.max_batch)
    for b in [int(x) for x in a.warmup.split(",") if x]:
        req = {"top": np.zeros((b, 180, 320, 3), np.uint8), "wrist_left": np.zeros((b, 168, 224, 3), np.uint8),
               "wrist_right": np.zeros((b, 168, 224, 3), np.uint8), "state": np.zeros((b, dim), np.float32),
               "prompt": ["Put the red cup in the white basket."] * b}
        for k in range(2):
            t = time.time()
            act, ms = srv.infer(req)
            print(f"warmup batch {b} #{k}: {1000 * (time.time() - t):.0f} ms total, model {ms:.0f} ms, actions {act.shape}",
                  flush=True)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", a.port))
    s.listen(4)
    print(f"SERVE_BATCH_READY port {a.port}", flush=True)
    # one thread per client (several sim processes, e.g. one per GPU); inference itself is serialised by a lock
    import threading

    lock = threading.Lock()

    def serve(c, addr):
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("connection from", addr, flush=True)
        n_req = 0
        try:
            while True:
                req = recv_msg(c)
                if req is None:
                    break
                t = time.monotonic()
                if "ping" in req:
                    send_msg(c, {"config": a.config, "dir": a.dir, "devices": str(jax.devices())})
                    continue
                with lock:
                    act, ms = srv.infer(req)
                send_msg(c, {"actions": act, "infer_ms": ms, "total_ms": 1000 * (time.monotonic() - t),
                             "noise_shape": (int(pol._model.action_horizon), int(pol._model.action_dim))})  # nvcomp-dsrl
                n_req += 1
                if n_req % 50 == 1:
                    print(f"{addr} req {n_req}: batch {len(act)}, model {ms:.0f} ms, total "
                          f"{1000 * (time.monotonic() - t):.0f} ms", flush=True)
        except (ConnectionError, OSError) as ex:
            print("connection error", ex, flush=True)
        finally:
            c.close()
            print("connection closed after", n_req, "requests", flush=True)

    while True:
        c, addr = s.accept()
        threading.Thread(target=serve, args=(c, addr), daemon=True).start()


if __name__ == "__main__":
    main()
