import re, sys
s = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="ignore").read())
ep = [m.start() for m in re.finditer(r"Global Step:\s+(\d+)/", s)]; R = []
for i, a in enumerate(ep):
    blk = s[a:ep[i + 1]] if i + 1 < len(ep) else s[a:]
    g = lambda k: (re.search(k + r"=([-0-9.e]+)", blk) or [None, None])[1]
    st = int(re.search(r"Global Step:\s+(\d+)/", blk).group(1)); n = float(g("num_trajectories") or 0); su = float(g("success_once") or 0)
    R.append((st, su * n, n, float(g("actor/approx_kl") or 0), float(g("ep_time_s") or 0)))
k = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for i in range(1, len(R), k):   # cycles of k epochs (60 s of sim = 3 epochs), skipping the first epoch
    c = R[i:i + k]
    if len(c) < k: break
    n = sum(x[2] for x in c); print(f"epochs {c[0][0]:3d}-{c[-1][0]:3d}: finished {n:4.0f} success {sum(x[1] for x in c) / max(n, 1):.2f} kl {sum(x[3] for x in c) / k:.3f}")
