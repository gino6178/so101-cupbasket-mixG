"""align_train.py <raw dir> [epochs]: wrist image -> xy offset (tip frame, mm) of the held cup from the cup under it.
Labels = the `align` array written by the recorder (V4_ALIGN_REC=1). Split by episode. Prints the held-out error."""
import glob, io, os, sys, random
import numpy as np
import torch, torch.nn as nn, torchvision
from PIL import Image
sys.path.insert(0, "/home/USER/real1206/tools"); import rl

root = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
files = sorted(glob.glob(root + "/al_*/ep_*.npz")); random.Random(0).shuffle(files)
S = []   # (jpeg bytes, arm, ex mm, ey mm, dz mm, episode id)
for k, f in enumerate(files):
    try:
        z = rl.load(f)
    except Exception as e:  # noqa: BLE001
        continue
    if "align" not in z: continue
    al = np.asarray(z["align"], np.float32)
    for a, key in ((0, "jpeg_wl"), (1, "jpeg_wr")):
        lab = al[:, 4 * a:4 * a + 4]; ok = np.isfinite(lab).all(1) & (np.hypot(lab[:, 0], lab[:, 1]) < 0.04) & (lab[:, 3] > -0.03) & (lab[:, 3] < 0.06)
        for t in np.nonzero(ok)[0]:
            S.append((bytes(z[key][t]), a, 1000 * lab[t, 0], 1000 * lab[t, 1], 1000 * lab[t, 3], k))
ne = len(files); cut = int(0.85 * ne)
tr = [s for s in S if s[5] < cut]; va = [s for s in S if s[5] >= cut]
print(f"episodes {ne}, labelled frames {len(S)} (train {len(tr)}, held-out {len(va)}); offset mm: median {np.median([np.hypot(s[2], s[3]) for s in S]):.1f}, p90 {np.percentile([np.hypot(s[2], s[3]) for s in S], 90):.1f}", flush=True)


class DS(torch.utils.data.Dataset):
    def __init__(self, s, aug): self.s, self.aug = s, aug
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        b, a, ex, ey, dz, _ = self.s[i]
        x = torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1)
        if self.aug:
            x = (x * random.uniform(0.7, 1.3) + random.uniform(-0.08, 0.08)).clamp(0, 1)
        return (x - 0.45) / 0.25, a, torch.tensor([ex, ey], dtype=torch.float32), dz


dev = "cuda"
net = torchvision.models.resnet18(weights=None); net.fc = nn.Linear(512, 4); net = net.to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-4)
dl = torch.utils.data.DataLoader(DS(tr, True), batch_size=128, shuffle=True, num_workers=12, drop_last=True)
dv = torch.utils.data.DataLoader(DS(va, False), batch_size=256, shuffle=False, num_workers=12)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=EPOCHS * len(dl))


def out_for(o, a):
    o = o.view(-1, 2, 2); return o[torch.arange(len(a)), a.to(o.device)]


for ep in range(EPOCHS):
    net.train(); tot = n = 0
    for x, a, y, _ in dl:
        p = out_for(net(x.to(dev)), a); loss = nn.functional.smooth_l1_loss(p, y.to(dev), beta=2.0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(x); n += len(x)
    net.eval(); E = []; Y = []; Z = []
    with torch.no_grad():
        for x, a, y, dz in dv:
            p = out_for(net(x.to(dev)), a).cpu(); E.append((p - y).numpy()); Y.append(y.numpy()); Z.append(np.asarray(dz))
    E = np.concatenate(E); Y = np.concatenate(Y); Z = np.concatenate(Z); en = np.hypot(E[:, 0], E[:, 1]); yn = np.hypot(Y[:, 0], Y[:, 1])
    print(f"epoch {ep}: train loss {tot / n:.3f} | held-out error mm: median {np.median(en):.2f}, p90 {np.percentile(en, 90):.2f}, p99 {np.percentile(en, 99):.2f}; within 2 mm {np.mean(en < 2):.2f}, within 4 mm {np.mean(en < 4):.2f}", flush=True)
print("by true offset (mm): " + "; ".join(f"{lo}-{hi}: median {np.median(en[(yn >= lo) & (yn < hi)]):.2f} p90 {np.percentile(en[(yn >= lo) & (yn < hi)], 90):.2f} (n={int(((yn >= lo) & (yn < hi)).sum())})" for lo, hi in ((0, 3), (3, 8), (8, 15), (15, 40)) if ((yn >= lo) & (yn < hi)).any()))
print("by height over the rim (mm): " + "; ".join(f"{lo}..{hi}: median {np.median(en[(Z >= lo) & (Z < hi)]):.2f} (n={int(((Z >= lo) & (Z < hi)).sum())})" for lo, hi in ((-30, 0), (0, 12), (12, 30), (30, 60)) if ((Z >= lo) & (Z < hi)).any()))
print(f"bias mm (mean error x, y): {E[:, 0].mean():+.2f} {E[:, 1].mean():+.2f}")
torch.save(net.state_dict(), "/home/USER/align_net.pt"); print("ALIGN_TRAIN_DONE")
