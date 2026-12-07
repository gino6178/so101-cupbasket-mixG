"""hx_patch.py <bimanual dir> <repo/sim/vla dir>: hi-res top image on the sim side (12/1). Idempotent; inert unless
V4_TOPHI is set (run with WX_TOP_RES=1280x720 so the native render has the pixels).

  V4_TOPHI=<H>x<W>     (392x448) the recorded / sent top image = the workspace window V4_TOP_CROP=x0,x1 (fractions of the
                       frame width, full height; default 0.185,0.828) of the native render, resized to H x W.
  V4_POL_TOPLO=1       the policy server still gets the old whole-frame 320 x 180 image (a 224 px student during DAgger
                       collection) while the recorder stores the hi-res one.
convert_to_lerobot.py: the top feature shape is read from the first episode; merge_lerobot.py: --link hard-links videos.
"""
import os
import re
import sys

bim, vla = sys.argv[1], sys.argv[2]
MARK = "# nvcomp-hires"


def patch(p, edits, n_expected=None):
    raw = open(p, encoding="utf-8", newline="").read()
    crlf = "\r\n" in raw
    s = raw.replace("\r", "")
    if MARK in s:
        print("already patched", p)
        return
    open(p + ".bak_hires", "w", encoding="utf-8", newline="").write(raw)
    for old, new, cnt in edits:
        if s.count(old) != cnt:
            raise SystemExit(f"{p}: anchor found {s.count(old)} times (want {cnt}):\n{old}")
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print("patched", p)


# ---- vla_record.py
patch(os.path.join(bim, "vla_record.py"), [
    ('TOP_WH, WR_WH = (320, 180), (224, 168)\n',
     '''TOP_WH, WR_WH = (320, 180), (224, 168)
# nvcomp-hires (12/1): V4_TOPHI=<H>x<W> -> the top image is the workspace window V4_TOP_CROP (x0,x1 of the frame width,
# full height) of the native render at H x W; obs_images also leaves the old whole-frame 320 x 180 image in st["top_lo"]
TOP_LO_WH = TOP_WH
_HI = os.environ.get("V4_TOPHI", "")
if _HI:
    TOP_WH = tuple(int(v) for v in _HI.split("x"))[::-1]
TOP_CROP = tuple(float(v) for v in os.environ.get("V4_TOP_CROP", "0.185,0.828").split(","))
''', 1),
    ('    top = F.interpolate(top, size=(TOP_WH[1], TOP_WH[0]), mode="bilinear", antialias=True, align_corners=False)\n',
     '''    if _HI:
        st["top_lo"] = F.interpolate(top, size=(TOP_LO_WH[1], TOP_LO_WH[0]), mode="bilinear", antialias=True,
                                     align_corners=False).round().clamp(0, 255).to(torch.uint8)
        wn_ = top.shape[-1]
        top = top[..., int(round(TOP_CROP[0] * wn_)):int(round(TOP_CROP[1] * wn_))]
    top = F.interpolate(top, size=(TOP_WH[1], TOP_WH[0]), mode="bilinear", antialias=True, align_corners=False)
''', 1),
])

# ---- oracle_cup_basket_v4.py (PolicyDriver)
patch(os.path.join(bim, "oracle_cup_basket_v4.py"), [
    ('            top, x = self.VR.obs_images(self.sc.env, self.st, False)\n',
     '''            top, x = self.VR.obs_images(self.sc.env, self.st, False)
            if os.environ.get("V4_POL_TOPLO") == "1":  # nvcomp-hires: a 224 px student gets the old whole frame
                top = self.st["top_lo"]
''', 2),
    ('        img = np.concatenate((rs(top, 800, 450), ',
     '''        if abs(top.shape[1] / top.shape[0] - 16 / 9) > 0.05:  # nvcomp-hires: letterbox a non-16:9 top into 800 x 450
            w2_ = min(800, int(round(450 * top.shape[1] / top.shape[0])) // 2 * 2)
            pan_ = np.zeros((450, 800, 3), np.uint8)
            pan_[:, (800 - w2_) // 2:(800 - w2_) // 2 + w2_] = rs(top, w2_, 450)
            rs0_ = rs
            rs = lambda a, w, h: pan_ if a is top else rs0_(a, w, h)  # noqa: E731
        img = np.concatenate((rs(top, 800, 450), ''', 1),
])

# ---- convert_to_lerobot.py
patch(os.path.join(vla, "convert_to_lerobot.py"), [
    ('''    kind = "video" if a.video else "image"
''',
     '''    kind = "video" if a.video else "image"
    _z0 = np.load(files[0], allow_pickle=True)  # nvcomp-hires: the top image size of this batch (320 x 180 or hi-res)
    _tw, _th = Image.open(io.BytesIO(_z0["jpeg_top"][0])).size
''', 1),
    ('"observation.images.top": {"dtype": kind, "shape": (180, 320, 3),',
     '"observation.images.top": {"dtype": kind, "shape": (_th, _tw, 3),', 1),
])

# ---- merge_lerobot.py
patch(os.path.join(vla, "merge_lerobot.py"), [
    ('    ap.add_argument("--move", action="store_true")\n',
     '    ap.add_argument("--move", action="store_true")\n'
     '    ap.add_argument("--link", action="store_true")  # nvcomp-hires: hard-link the videos (no extra disk)\n', 1),
    ('                (shutil.move if a.move else shutil.copy2)(vs, vd)',
     '                (os.link if a.link else shutil.move if a.move else shutil.copy2)(os.path.realpath(vs) if a.link else vs, vd)', 1),
])
print("HX_PATCH_OK")
