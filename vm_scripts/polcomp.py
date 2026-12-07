"""polcomp.py <out_dir> <tagA> <labelA> <tagB> <labelB>: per episode, stack the two policy-input clips (A over B),
pad the shorter with its last frame dimmed, banner with label + result + time; plus all.mp4 concatenation."""
import glob, json, os, re, sys
import numpy as np, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
try:
    FONT = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
except Exception:
    FONT = ImageFont.load_default()
out, ta, la, tb, lb = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
W = "/home/USER/v4w/wx/v4rec_%s"
def res(t):
    return {json.loads(l)["ep"]: json.loads(l) for l in open(W % t + "/episodes.jsonl")}
RA, RB = res(ta), res(tb)
def clip(t, ep):
    f = glob.glob(W % t + f"/inputs/ep{ep:03d}_*.mp4")
    return [fr for fr in iio.get_reader(f[0])] if f else []
def lab(img):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for t, xy in (("D435 top (320x180)", (8, 6)), ("wrist L", (808, 6)), ("wrist R", (808, 231))):
        d.text(xy, t, fill=(255, 255, 0), font=FONT)
    return np.asarray(im)
def banner(img, txt, col):
    b = Image.new("RGB", (img.shape[1], 40)); ImageDraw.Draw(b).text((10, 8), txt, fill=col, font=FONT)
    return np.concatenate((np.asarray(b), img), 0)
allf = []
for ep in sorted(set(RA) & set(RB)):
    A, B = clip(ta, ep), clip(tb, ep)
    if not A or not B:
        continue
    n = max(len(A), len(B))
    ra, rb = RA[ep], RB[ep]
    fr = []
    for i in range(n):
        a = A[min(i, len(A) - 1)].copy(); b = B[min(i, len(B) - 1)].copy()
        if i >= len(A): a = (a * 0.45).astype(np.uint8)
        if i >= len(B): b = (b * 0.45).astype(np.uint8)
        t = i / 15.0
        sa = f"{la}  ep{ep}  {'OK' if ra['ok'] else 'FAIL'} {ra['t']:.1f}s   t={min(t, ra['t']):.1f}s"
        sb = f"{lb}  ep{ep}  {'OK' if rb['ok'] else 'FAIL'} {rb['t']:.1f}s   t={min(t, rb['t']):.1f}s"
        fr.append(np.concatenate((banner(lab(a), sa, (80, 255, 80)), banner(lab(b), sb, (255, 200, 80))), 0))
    iio.mimwrite(f"{out}/ep{ep:03d}.mp4", fr, fps=15, codec="libx264", quality=6)
    allf += fr
    print(ep, ra["ok"], round(ra["t"], 1), rb["ok"], round(rb["t"], 1), len(fr))
iio.mimwrite(f"{out}/all.mp4", allf, fps=15, codec="libx264", quality=6)
print("COMP_DONE")
