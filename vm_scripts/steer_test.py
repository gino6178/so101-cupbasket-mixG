"""steer_test.py <req.pkl> <host:port>: how much of pi0.5's action variability can be steered through the LOW-FREQUENCY part
of the flow noise? noise[t] = sum_k w_k * phi_k(t) (M orthonormal DCT modes over the horizon, w_k in R^32) + the i.i.d.
remainder; with w ~ N(0, I) this is exactly N(0, I) noise. For each M: std of the executed actions (first 10 steps) over
K draws when (B) only the low-frequency part changes, (C) only the remainder changes, vs (A) everything changes."""
import pickle, socket, struct, sys
import numpy as np
req = pickle.load(open(sys.argv[1], "rb")); host, port = sys.argv[2].split(":")
c = socket.create_connection((host, int(port)))
def call(r):
    b = pickle.dumps(r, protocol=4); c.sendall(struct.pack("<Q", len(b)) + b)
    n = struct.unpack("<Q", c.recv(8, socket.MSG_WAITALL))[0]; buf = bytearray()
    while len(buf) < n: buf += c.recv(min(n - len(buf), 1 << 22))
    return pickle.loads(bytes(buf))
H, D, B, K = 30, 32, len(req["prompt"]), 8
rng = np.random.default_rng(0)
def basis(M):
    t = (np.arange(H) + 0.5) / H
    P = np.stack([np.ones(H) / np.sqrt(H)] + [np.sqrt(2.0 / H) * np.cos(np.pi * k * t) for k in range(1, M)], 0)  # M x H orthonormal
    return P
def compose(P, w, eps):   # w [B, M, D], eps [B, H, D]
    low = np.einsum("mh,bmd->bhd", P, w)
    res = eps - np.einsum("mh,bmd->bhd", P, np.einsum("mh,bhd->bmd", P, eps))
    return (low + res).astype(np.float32)
def acts(noise):
    return np.asarray(call({**req, "noise": noise})["actions"])[:, :10]   # executed part
A_ = np.stack([acts(rng.standard_normal((B, H, D)).astype(np.float32)) for _ in range(K)])
sa = A_.std(0)
print("state dims: arm joints 0-4, gripper 5, 6-10, 11, slides 12-13;  A = all noise varies: mean std arm %.4f rad, gripper %.4f, slide %.5f" % (sa[..., [0,1,2,3,4,6,7,8,9,10]].mean(), sa[..., [5, 11]].mean(), sa[..., [12, 13]].mean()))
for M in (1, 2, 4, 8):
    P = basis(M); w0 = rng.standard_normal((B, M, D)); e0 = rng.standard_normal((B, H, D))
    Bv = np.stack([acts(compose(P, rng.standard_normal((B, M, D)), e0)) for _ in range(K)]).std(0)
    Cv = np.stack([acts(compose(P, w0, rng.standard_normal((B, H, D)))) for _ in range(K)]).std(0)
    f = lambda x, ix: x[..., ix].mean()
    arm, gr = [0,1,2,3,4,6,7,8,9,10], [5, 11]
    print(f"M={M} ({M*D:3d}-d action): low-freq varies -> arm std {f(Bv,arm):.4f} ({f(Bv,arm)/f(sa,arm):.2f} of A), gripper {f(Bv,gr):.4f} ({f(Bv,gr)/max(f(sa,gr),1e-9):.2f}) | remainder varies -> arm {f(Cv,arm):.4f} ({f(Cv,arm)/f(sa,arm):.2f}), gripper {f(Cv,gr):.4f} ({f(Cv,gr)/max(f(sa,gr),1e-9):.2f})")
# the reference's tiling for comparison
T = np.stack([acts(np.repeat(rng.standard_normal((B, 1, D)), H, 1).astype(np.float32)) for _ in range(K)])
print("tiled vector (reference): arm std %.4f gripper %.4f | mean |action - mean of A| arm %.4f (A's own spread %.4f)" % (T.std(0)[..., [0,1,2,3,4,6,7,8,9,10]].mean(), T.std(0)[..., [5,11]].mean(), np.abs(T.mean(0) - A_.mean(0))[..., [0,1,2,3,4,6,7,8,9,10]].mean(), sa[..., [0,1,2,3,4,6,7,8,9,10]].mean()))
