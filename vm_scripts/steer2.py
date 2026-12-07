"""steer2.py <req.pkl> <host:port>: which noise DIMENSIONS matter (0-13 = the robot's 14 action dims, 14-31 = padding), and
how far does the action move when the low-frequency coefficients are scaled beyond N(0,1) (authority vs staying sane)."""
import pickle, socket, struct, sys
import numpy as np
req = pickle.load(open(sys.argv[1], "rb")); host, port = sys.argv[2].split(":")
c = socket.create_connection((host, int(port)))
def call(r):
    b = pickle.dumps(r, protocol=4); c.sendall(struct.pack("<Q", len(b)) + b)
    n = struct.unpack("<Q", c.recv(8, socket.MSG_WAITALL))[0]; buf = bytearray()
    while len(buf) < n: buf += c.recv(min(n - len(buf), 1 << 22))
    return pickle.loads(bytes(buf))
H, D, B, K, M = 30, 32, len(req["prompt"]), 8, 8
rng = np.random.default_rng(1)
t = (np.arange(H) + 0.5) / H
P = np.stack([np.ones(H) / np.sqrt(H)] + [np.sqrt(2.0 / H) * np.cos(np.pi * k * t) for k in range(1, M)], 0)
def compose(w, eps, dims):          # w [B, M, len(dims)]
    out = eps.copy()
    sub = eps[..., dims]
    out[..., dims] = sub - np.einsum("mh,bmd->bhd", P, np.einsum("mh,bhd->bmd", P, sub)) + np.einsum("mh,bmd->bhd", P, w)
    return out.astype(np.float32)
acts = lambda nz: np.asarray(call({**req, "noise": nz})["actions"])[:, :10]
arm, gr = [0,1,2,3,4,6,7,8,9,10], [5, 11]
e0 = rng.standard_normal((B, H, D))
A_ = np.stack([acts(rng.standard_normal((B, H, D)).astype(np.float32)) for _ in range(K)]); sa = A_.std(0)
for nm, dims in (("dims 0-13", list(range(14))), ("dims 14-31", list(range(14, 32)))):
    V = np.stack([acts(compose(rng.standard_normal((B, M, len(dims))), e0, dims)) for _ in range(K)]).std(0)
    print(f"low-freq (M={M}) of {nm} varies: arm std {V[..., arm].mean():.4f} ({V[..., arm].mean()/sa[..., arm].mean():.2f} of all-noise), gripper {V[..., gr].mean():.4f} ({V[..., gr].mean()/sa[..., gr].mean():.2f})")
dims = list(range(14)); base = acts(compose(np.zeros((B, M, 14)), e0, dims)); d = rng.standard_normal((B, M, 14)); d /= np.sqrt((d ** 2).mean())
for sc in (1, 2, 3, 5, 8):
    a = acts(compose(sc * d, e0, dims)); dv = np.abs(a - base)
    jerk = np.abs(np.diff(a[..., arm], axis=1)).max()
    print(f"scale {sc}: mean |action shift| arm {dv[..., arm].mean():.4f} rad (max {dv[..., arm].max():.3f}), gripper {dv[..., gr].mean():.4f} (max {dv[..., gr].max():.3f}), largest step-to-step arm jump {jerk:.3f} rad")
print("per-env gripper std over all-noise draws (which envs are at a gripper decision):", np.round(sa[..., gr].max(1).max(1), 3).tolist())
