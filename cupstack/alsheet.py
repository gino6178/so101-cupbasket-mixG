import sys, glob, io, numpy as np
sys.path.insert(0, "/home/USER/real1206/tools"); import rl
from PIL import Image, ImageDraw
fs = sorted(glob.glob("/mnt/s1/vla_align/al_*/ep_*.npz"))[:40:10]; tiles = []
for f in fs:
    z = rl.load(f); al = np.asarray(z["align"], np.float32)
    for a, key in ((0, "jpeg_wl"), (1, "jpeg_wr")):
        lab = al[:, 4 * a:4 * a + 4]; ok = np.nonzero(np.isfinite(lab).all(1))[0]
        if len(ok) < 30: continue
        e = 1000 * np.hypot(lab[ok, 0], lab[ok, 1])
        for tgt in (25, 15, 8, 3, 0.5):
            t = ok[int(np.argmin(np.abs(e - tgt)))]
            im = Image.open(io.BytesIO(z[key][t])).convert("RGB"); d = ImageDraw.Draw(im)
            d.text((3, 2), "off %.0f mm (x %+.0f y %+.0f) dz %+.0f" % (1000 * np.hypot(lab[t, 0], lab[t, 1]), 1000 * lab[t, 0], 1000 * lab[t, 1], 1000 * lab[t, 3]), fill="yellow")
            tiles.append(im)
        break
w, h = tiles[0].size; cols = 5; rows = (len(tiles) + cols - 1) // cols
S = Image.new("RGB", (cols * w, rows * h))
for k, im in enumerate(tiles): S.paste(im, ((k % cols) * w, (k // cols) * h))
S.save("/home/USER/align_sheet.jpg", quality=88); print(S.size, len(tiles))
