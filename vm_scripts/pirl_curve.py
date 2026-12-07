import re, sys
s = open(sys.argv[1], errors="ignore").read()
s = re.sub(r"\x1b\[[0-9;]*m", "", s)
ep = [m.start() for m in re.finditer(r"Global Step:\s+(\d+)/", s)]
out = []
for i, a in enumerate(ep):
    blk = s[a:ep[i + 1]] if i + 1 < len(ep) else s[a:]
    g = lambda k: (re.search(k + r"=([-0-9.e]+)", blk) or [None, None])[1]
    step = re.search(r"Global Step:\s+(\d+)/", blk).group(1)
    out.append((step, g("success_once"), g("num_trajectories"), g("ep_time_s"), g("actor/approx_kl"), g("critic/value_loss"), g("actor/policy_loss")))
print("step succ ntraj ep_time kl vloss ploss")
for o in out: print(" ".join(str(x) for x in o))
