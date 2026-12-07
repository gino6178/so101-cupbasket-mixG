"""serve_noise_patch.py <serve_batch.py>: optional per-request initial noise for the flow sampler (DSRL, 12/3).
Idempotent; a request without "noise" behaves exactly as before.

  req["noise"]: [B, D] float32 (one vector per env, repeated over the action horizon, as in nakamotoo/dsrl_pi0)
                or [B, H, D]. D = the model's action dim (32), H = action horizon (30).
The reply also carries "noise_shape" so the client can check D / H once.
"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
MARK = "# nvcomp-dsrl"
if MARK in s:
    print("already patched", p)
    raise SystemExit(0)
EDITS = [
    ('''            self.rng, r = jax.random.split(self.rng)
            t = time.monotonic()
            act = np.asarray(self.pol._sample_actions(r, _model.Observation.from_dict(batch)))
''',
     '''            self.rng, r = jax.random.split(self.rng)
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
'''),
    ('''                send_msg(c, {"actions": act, "infer_ms": ms, "total_ms": 1000 * (time.monotonic() - t)})
''',
     '''                send_msg(c, {"actions": act, "infer_ms": ms, "total_ms": 1000 * (time.monotonic() - t),
                             "noise_shape": (int(pol._model.action_horizon), int(pol._model.action_dim))})  # nvcomp-dsrl
'''),
]
for old, new in EDITS:
    if s.count(old) != 1:
        raise SystemExit(f"{p}: anchor found {s.count(old)} times (want 1):\n{old}")
    s = s.replace(old, new)
open(p + ".bak_dsrl", "w", encoding="utf-8").write(open(p, encoding="utf-8").read())
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("SERVE_NOISE_PATCH_OK")
