"""op_patch.py <openpi root>: hi-res top image for pi0 / pi0.5 (12/1). Idempotent; everything is inert unless the env
NV_TOP_RES=<H>x<W> (multiples of 14, e.g. 392x448) is set.

  NV_TOP_RES   model input size of base_0_rgb (the wrists stay 224 x 224).
  NV_TOP_CROP  x0,x1 (fractions of the frame width, default 0.185,0.828): a top frame WIDER than this window's aspect
               (the old 320 x 180 recordings, a raw 16:9 camera frame) is cropped to it over the full height before the
               resize; a frame that already has the model's aspect (new recordings) passes through.

Touches: models/siglip.py (learned posemb stays 16 x 16 in the checkpoint and is resampled to the actual patch grid, as
big_vision does for the 448 px PaliGemma), models/model.py (preprocess_observation per-key size), transforms.py
(ResizeImages per-key size + crop)."""
import os
import sys

root = sys.argv[1]
MARK = "# nvcomp-hires"


def patch(rel, edits, header=""):
    p = os.path.join(root, rel)
    s = open(p, encoding="utf-8").read()
    if MARK in s:
        print("already patched", rel)
        return
    open(p + ".bak_hires", "w", encoding="utf-8").write(s)
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {s.count(old)} times:\n{old}")
        s = s.replace(old, new)
    if header:
        # after the module docstring / first import line
        i = s.index("\nimport ")
        s = s[:i] + "\n" + header + s[i:]
    open(p, "w", encoding="utf-8").write(s)
    print("patched", rel)


# ---- siglip.py
patch("src/openpi/models/siglip.py", [(
    '''    if typ == "learn":
        return self.param(''',
    '''    if typ == "learn" and os.environ.get("NV_TOP_RES") and int(np.prod(seqshape)) != 256:  # nvcomp-hires
        # the checkpoint's 16 x 16 grid (224 px), bilinearly resampled to this image's patch grid
        pe = self.param(name, nn.initializers.normal(stddev=1 / np.sqrt(width)), (1, 256, width), dtype)
        pe = _nv_jax.image.resize(pe.reshape(1, 16, 16, width), (1, int(seqshape[0]), int(seqshape[1]), width), "bilinear")
        return pe.reshape(1, int(np.prod(seqshape)), width)
    if typ == "learn":
        return self.param(''')], header="import os  # nvcomp-hires\nimport jax as _nv_jax  # nvcomp-hires")

# ---- model.py
patch("src/openpi/models/model.py", [(
    '''        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad(image, *image_resolution)''',
    '''        res_ = image_resolution  # nvcomp-hires: base_0_rgb at NV_TOP_RES=<H>x<W>
        if key == "base_0_rgb" and os.environ.get("NV_TOP_RES"):
            res_ = tuple(int(v) for v in os.environ["NV_TOP_RES"].split("x"))
        if tuple(image.shape[1:3]) != tuple(res_):
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {res_}")
            image = image_tools.resize_with_pad(image, *res_)''')], header="import os  # nvcomp-hires")

# ---- transforms.py
patch("src/openpi/transforms.py", [(
    '''        data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
        return data''',
    '''        if not os.environ.get("NV_TOP_RES"):  # nvcomp-hires
            data["image"] = {k: image_tools.resize_with_pad(v, self.height, self.width) for k, v in data["image"].items()}
            return data
        th, tw = (int(v) for v in os.environ["NV_TOP_RES"].split("x"))
        x0, x1 = (float(v) for v in os.environ.get("NV_TOP_CROP", "0.185,0.828").split(","))
        out = {}
        for k, v in data["image"].items():
            if k != "base_0_rgb":
                out[k] = image_tools.resize_with_pad(v, self.height, self.width)
                continue
            v = np.asarray(v)
            h, w = v.shape[-3], v.shape[-2]
            if w / h > 1.05 * tw / th:  # a full (16:9) frame: keep the workspace window, full height
                a, b = int(round(x0 * w)), int(round(x1 * w))
                v = v[..., :, a:b, :]
            out[k] = image_tools.resize_with_pad(v, th, tw)
        data["image"] = out
        return data''')], header="import os  # nvcomp-hires")
print("OP_PATCH_OK")
