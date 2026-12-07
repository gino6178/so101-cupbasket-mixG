"""Masks + meta of ``det_record`` -> Ultralytics YOLO-seg dataset (labels, data.yaml, per-view lists, stats, contact
sheet). Needs numpy, opencv, pillow (e.g. ``C:\\Users\\yu9br\\.conda\\envs\\yolo_new\\python.exe``); no Isaac Lab.

  python det_labels.py build <dataset_dir> [--min-px 150] [--keep-ambiguous]
  python det_labels.py sheet <dataset_dir> <out.png> [--n 20] [--seed 0] [--split train]
  python det_labels.py vars <dataset_dir>       (distribution of every logged randomisation variable)

Per instance (mask id 2-10 = obj0-5, basket0-2; the class comes from the settled pose in meta):
  * top view: pixels outside the object's projected bounding circle are dropped (a neighbouring env far away in the
    background has the same semantic id);
  * connected components smaller than max(20 px, 2 % of the largest) are dropped;
  * instances with < min-px visible pixels are skipped; several remaining parts (occlusion) are bridged into one
    polygon (zero-width cuts, as Ultralytics' merge_multi_segment); polygons simplified to ~1 px.
Images where a labelled vessel rests in an ambiguous tilt (30-60 or 120-150 deg from upright) or still moves
(> 0.15 m/s) are dropped unless --keep-ambiguous (the class there is not well defined).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys

import cv2
import numpy as np

CLASSES = ("cup_upright", "cup_upside_down", "cup_lying", "bowl_upright", "bowl_upside_down", "bowl_lying",
           "basket_upright", "basket_upside_down", "basket_lying")  # v1c: + basket_lying (nc 8 -> 9)
HEIGHT = {"cup": 0.0557, "bowl": 0.0361, "basket": 0.030}
RADIUS = {"cup": 0.045, "bowl": 0.052, "basket": 0.118}
COLORS = ((255, 60, 60), (255, 160, 0), (255, 255, 0), (0, 200, 255), (0, 90, 255), (180, 80, 255), (60, 255, 60),
          (255, 255, 255), (255, 0, 160))


def quat_up(q):
    x, y, z, w = q
    return np.array((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))


def project(meta, p):
    R = np.array(meta["cam_R"])
    d = R.T @ (np.asarray(p) - np.array(meta["cam_pos"]))
    if d[2] <= 0.02:
        return None
    K = np.array(meta["K"])
    return K[0, 0] * d[0] / d[2] + K[0, 2], K[1, 1] * d[1] / d[2] + K[1, 2], d[2]


def project_any(meta, p):
    """Env-frame point -> (u, v, depth) in the saved image: pinhole K for the top view, the OV9732 lens model
    (division distortion, see meta lens.project) for wrist views."""
    R = np.array(meta["cam_R"])
    d = R.T @ (np.asarray(p, float) - np.array(meta["cam_pos"]))
    if d[2] <= 0.005:
        return None
    if meta["view"] == "top":
        K = np.array(meta["K"])
        return K[0, 0] * d[0] / d[2] + K[0, 2], K[1, 1] * d[1] / d[2] + K[1, 2], d[2]
    L = meta["lens"]
    k1 = L["k1"]
    xu, yu = d[0] / d[2], d[1] / d[2]
    ru = math.hypot(xu, yu)
    if abs(k1) < 1e-9 or ru < 1e-9:
        rd = ru
    else:
        disc = 1 - 4 * k1 * ru * ru
        if disc < 0:
            return None
        rd = (1 - math.sqrt(disc)) / (2 * k1 * ru)
    sc = rd / ru if ru > 1e-9 else 1.0
    T = math.tan(math.radians(L["dfov_deg"]) / 2)
    rc = 2 * T / (1 + math.sqrt(1 - 4 * T * T * k1))
    W, H = L.get("out_wh", (640, 480))
    f = math.hypot(W / 2, H / 2) / rc
    ps = L.get("pp_scale", 5.0)
    return W / 2 + ps * L["pp"][0] + f * xu * sc, H / 2 + ps * L["pp"][1] + f * yu * sc, d[2]


def keypoints(meta, rec, mask):
    """4 keypoints (u, v, vis) in pixels. Vessels: k0 bottom centre (outside of the closed bottom), k1 rim centre
    (centre of the opening), k2 = k3 = unused (0, 0, 0). Baskets: outer top-rim corners; the long side (180 x 120
    inner, so 186 x 126 outer) whose midpoint is higher in the image is the far side: k0 far-left, k1 far-right,
    k2 near-right, k3 near-left (clockwise in the image). vis: 0 outside the image, 1 inside but the instance map shows
    another object / the robot there (occluded), 2 otherwise (own pixels, or background seen through / around it)."""
    H, W = mask.shape
    if rec["kind"] == "basket":
        pts = [project_any(meta, c) for c in rec["rim_corners"]]
        if any(p is None for p in pts):
            return None
        a = [pts[0], pts[3]]  # +y long side (body corners +x+y, -x+y)
        b = [pts[1], pts[2]]  # -y long side
        far, near = (a, b) if (a[0][1] + a[1][1]) < (b[0][1] + b[1][1]) else (b, a)
        far = sorted(far, key=lambda q: q[0])
        near = sorted(near, key=lambda q: -q[0])
        order = far + near
    else:
        order = [project_any(meta, rec["bottom_centre"]), project_any(meta, rec["rim_centre"])]
    out = []
    for q in order:
        if q is None:
            out.append((0.0, 0.0, 0))
            continue
        u, v = q[0], q[1]
        if not (0 <= u < W and 0 <= v < H):
            out.append((0.0, 0.0, 0))
            continue
        idv = int(mask[int(v), int(u)])
        out.append((u, v, 1 if (idv != 0 and idv != rec["id"]) else 2))
    while len(out) < 4:
        out.append((0.0, 0.0, 0))
    return out


def merge_segments(segs):
    """Bridge several closed contours (k, 2) into one polygon with zero-width cuts at their closest points."""
    segs = sorted(segs, key=lambda s: -cv2.contourArea(s.astype(np.float32)))
    poly = segs[0]
    for s in segs[1:]:
        d = ((poly[:, None, :] - s[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(d.argmin(), d.shape)
        poly = np.concatenate((poly[:i + 1], s[j:], s[:j + 1], poly[i:]))
    return poly


def instance_polygon(mask_bool, meta, rec, min_px):
    m = mask_bool.astype(np.uint8)
    if meta["view"] == "top":
        c = np.array(rec["pos"], float) + quat_up(rec["quat_xyzw"]) * HEIGHT[rec["kind"]] / 2
        pr = project(meta, c)
        if pr is not None:
            u, v, z = pr
            r = meta["K"][0][0] * RADIUS[rec["kind"]] / z * 1.35 + 12
            keep = np.zeros_like(m)
            cv2.circle(keep, (int(round(u)), int(round(v))), int(math.ceil(r)), 1, -1)
            m &= keep
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    ok = [k + 1 for k, a in enumerate(areas) if a >= max(20, 0.02 * big)]
    m = np.isin(cc, ok).astype(np.uint8)
    px = int(m.sum())
    if px < min_px:
        return None, px
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    eps = 1.0 if meta["view"] == "top" else 0.8
    segs = []
    for c in cs:
        if cv2.contourArea(c) < 4:
            continue
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(a) >= 3:
            segs.append(a.astype(np.float64))
    if not segs:
        return None, px
    return merge_segments(segs), px


def _one(job):
    """One image: YOLO-seg + YOLO-pose label files (and the pose image hard link). Returns a summary."""
    root, split, mp, min_px, keep_ambiguous = job
    pose_root = os.path.join(root, "pose")
    meta = json.load(open(mp))
    name = meta["image"]
    img = os.path.join(root, "images", split, name + ".jpg")
    if not os.path.exists(img):
        return None
    view = meta["view"]
    mask = np.array(cv2.imread(os.path.join(root, "masks", split, name + ".png"), cv2.IMREAD_UNCHANGED))
    H, W = mask.shape[:2]
    lines, plines, bad = [], [], None
    kp_vis = np.zeros((2, 3), int)
    for rec in meta["objects"]:
        if rec["visible_px"] < min_px * 0.5:
            continue
        poly, px = instance_polygon(mask == rec["id"], meta, rec, min_px)
        if poly is None:
            continue
        if rec["kind"] != "basket" and not keep_ambiguous:
            if rec.get("ambiguous"):
                bad = "ambiguous"
            elif rec["speed"] > 0.15:
                bad = "moving"
        xy = (poly / np.array((W, H))).clip(0, 1)
        lines.append(f"{rec['class']} " + " ".join(f"{v:.5f}" for v in xy.reshape(-1)))
        kp = keypoints(meta, rec, mask) if ("rim_corners" in rec or "rim_centre" in rec) else None
        if kp is not None:
            x0, y0 = xy.min(0)
            x1, y1 = xy.max(0)
            plines.append(f"{rec['class']} {(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {x1 - x0:.5f} {y1 - y0:.5f} " +
                          " ".join(f"{u / W:.5f} {v / H:.5f} {vis}" if vis else "0 0 0" for u, v, vis in kp))
            for u, v, vis in (kp[:2] if rec["kind"] != "basket" else kp):
                kp_vis[int(rec["kind"] == "basket"), vis] += 1
    lab = os.path.join(root, "labels", split, name + ".txt")
    plab = os.path.join(pose_root, "labels", split, name + ".txt")
    if bad:
        for f in (lab, plab):
            if os.path.exists(f):
                os.remove(f)
        return {"split": split, "view": view, "bad": bad}
    with open(lab, "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    with open(plab, "w") as fh:
        fh.write("\n".join(plines) + ("\n" if plines else ""))
    pimg = os.path.join(pose_root, "images", split, name + ".jpg")
    if not os.path.exists(pimg):
        try:
            os.link(img, pimg)  # hard link: same bytes, no copy
        except OSError:
            import shutil

            shutil.copyfile(img, pimg)
    return {"split": split, "view": view, "bad": None, "img": os.path.abspath(img).replace("\\", "/"),
            "cls": [int(ln.split()[0]) for ln in lines], "kp_vis": kp_vis}


def build(root, min_px=150, keep_ambiguous=False, workers=None):
    from multiprocessing import Pool

    stats = {s: {v: {"images": 0, "dropped": 0, "instances": [0] * len(CLASSES), "neg": 0} for v in ("top", "wrist")}
             for s in ("train", "val")}
    lists = {}
    drops = {"ambiguous": 0, "moving": 0}
    pose_root = os.path.join(root, "pose")
    kp_vis = np.zeros((2, 3), int)  # vessels / baskets x vis 0 / 1 / 2
    jobs = []
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
        os.makedirs(os.path.join(pose_root, "labels", split), exist_ok=True)
        os.makedirs(os.path.join(pose_root, "images", split), exist_ok=True)
        jobs += [(root, split, mp, min_px, keep_ambiguous) for mp in sorted(glob.glob(os.path.join(root, "meta", split, "*.json")))]
    with Pool(workers or max(1, (os.cpu_count() or 4) - 2)) as pool:
        for k, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=32)):
            if k % 5000 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
            if r is None:
                continue
            s = stats[r["split"]][r["view"]]
            if r["bad"]:
                drops[r["bad"]] += 1
                s["dropped"] += 1
                continue
            s["images"] += 1
            s["neg"] += not r["cls"]
            for c in r["cls"]:
                s["instances"][c] += 1
            kp_vis += r["kp_vis"]
            lists.setdefault((r["split"], r["view"]), []).append(r["img"])
    for (split, view), v in lists.items():
        with open(os.path.join(root, f"{split}_{view}.txt"), "w") as fh:
            fh.write("\n".join(sorted(v)) + "\n")
    for split in ("train", "val"):
        both = lists.get((split, "top"), []) + lists.get((split, "wrist"), [])
        with open(os.path.join(root, f"{split}_all.txt"), "w") as fh:
            fh.write("\n".join(sorted(both)) + "\n")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    absroot = os.path.abspath(root).replace("\\", "/")
    for fn, tr, va in (("data.yaml", "train_all.txt", "val_all.txt"), ("data_top.yaml", "train_top.txt", "val_top.txt"),
                       ("data_wrist.yaml", "train_wrist.txt", "val_wrist.txt")):
        with open(os.path.join(root, fn), "w") as fh:
            fh.write(f"# sim_det synthetic cup / bowl / basket detector data (det_record.py + det_labels.py)\n"
                     f"path: {absroot}\ntrain: {tr}\nval: {va}\nnames:\n{names}\n")
    for split in ("train", "val"):
        for view in ("top", "wrist", "all"):
            src = os.path.join(root, f"{split}_{view}.txt")
            if os.path.exists(src):
                with open(os.path.join(pose_root, f"{split}_{view}.txt"), "w") as fh:
                    fh.write("".join(l.replace("/images/", "/pose/images/", 1).replace(absroot + "/pose/images/", absroot + "/pose/images/")
                                     for l in open(src)))
    with open(os.path.join(root, "data_pose.yaml"), "w") as fh:
        fh.write("# YOLO-pose labels for the same images (hard links under pose/images). Keypoints per instance:\n"
                 "#   cups / bowls: k0 bottom centre (outside of the closed bottom), k1 rim (opening) centre, k2 k3 unused (0 0 0)\n"
                 "#   baskets (also basket_lying: on a long side, open face vertical): open-face corners, far long side first: k0 far-left, k1 far-right, k2 near-right, k3 near-left\n"
                 "#   vis 0 outside the image, 1 occluded by another object / robot, 2 visible\n"
                 "# The basket order is defined in IMAGE space, so train with fliplr: 0.0 (a mirrored image would need a\n"
                 "# different basket permutation than the vessels; flip_idx below is identity).\n"
                 f"path: {absroot}/pose\ntrain: train_all.txt\nval: val_all.txt\nkpt_shape: [4, 3]\nflip_idx: [0, 1, 2, 3]\n"
                 f"names:\n{names}\n")
    out = {"classes": CLASSES, "stats": stats, "dropped": drops, "min_px": min_px,
           "keypoint_vis_counts": {"vessel_k0k1": kp_vis[0].tolist(), "basket_k0_3": kp_vis[1].tolist(), "order": "vis 0/1/2"}}
    json.dump(out, open(os.path.join(root, "stats.json"), "w"), indent=1)
    for split in ("train", "val"):
        for view in ("top", "wrist"):
            s = stats[split][view]
            print(f"{split:5s} {view:5s} images={s['images']:6d} neg={s['neg']:4d} dropped={s['dropped']:4d} "
                  + " ".join(f"{c}={n}" for c, n in zip(CLASSES, s["instances"])))
    print("dropped:", drops)
    print("keypoint vis (0 out / 1 occluded / 2 visible): vessels", kp_vis[0].tolist(), "baskets", kp_vis[1].tolist())


def variables(root):
    """Distribution of every logged randomisation variable (images that have a label file) -> stats_vars.json."""
    num, cat = {}, {}

    def add(k, v):
        num.setdefault(k, []).append(float(v))

    def addc(k, v):
        d = cat.setdefault(k, {})
        d[str(v)] = d.get(str(v), 0) + 1

    for split in ("train", "val"):
        for mp in glob.glob(os.path.join(root, "meta", split, "*.json")):
            m = json.load(open(mp))
            if not os.path.exists(os.path.join(root, "labels", split, m["image"] + ".txt")):
                continue
            v = m["view"]
            addc(f"{v}.extreme_colours", m.get("extreme_colours"))
            addc(f"{v}.desk", m.get("desk_kind") or ("black" if m.get("desk_rgb") is None else "other"))
            addc(f"{v}.arms_present", sum(m.get("arms", [])))
            add(f"{v}.jpeg_q", m["jpeg_q"])
            if v == "top":
                add("top.fx", m["K"][0][0])
                add("top.cx_off", m["K"][0][2] - m["w"] / 2)
                add("top.cy_off", m["K"][1][2] - m["h"] / 2)
                for i, a in enumerate("xyz"):
                    add(f"top.cam_d{a}_m", m["cam_jitter"]["dpos_m"][i])
                    add(f"top.cam_r{a}_deg", m["cam_jitter"]["drot_deg"][i])
            else:
                add("wrist.dfov_deg", m["lens"]["dfov_deg"])
                add("wrist.k1", m["lens"]["k1"])
            for k, x in m.get("aug", {}).items():
                if isinstance(x, bool):
                    addc(f"{v}.{k}", x)
                elif isinstance(x, (int, float)):
                    add(f"{v}.{k}", x)
            objs = [o for o in m["objects"] if o["visible_px"] >= 150]
            addc(f"{v}.n_visible_objects", len(objs))
            addc(f"{v}.n_visible_vessels", sum(o["kind"] != "basket" for o in objs))
            for o in objs:
                if o["kind"] == "basket":
                    continue
                addc(f"{v}.vessel_stack_level", o["stack_level"])
                addc(f"{v}.vessel_in_basket", o["in_basket"] is not None)
                addc(f"{v}.vessel_colour", o["colour"])
                add(f"{v}.vessel_roughness", o.get("roughness") or 0)
                addc(f"{v}.vessel_pose_x_place", f"{o['kind']}_{o['pose']}_{'basket' if o['in_basket'] else 'table'}"
                                                 f"{'_stacked' if o['stack_level'] else ''}")
    out = {"numeric": {k: {"n": len(x), "mean": round(float(np.mean(x)), 4), "min": round(float(np.min(x)), 4),
                           "p10": round(float(np.percentile(x, 10)), 4), "p50": round(float(np.percentile(x, 50)), 4),
                           "p90": round(float(np.percentile(x, 90)), 4), "max": round(float(np.max(x)), 4)} for k, x in sorted(num.items())},
           "categorical": {k: dict(sorted(d.items())) for k, d in sorted(cat.items())}}
    json.dump(out, open(os.path.join(root, "stats_vars.json"), "w"), indent=1)
    for k, d in out["categorical"].items():
        print(k, d)
    for k, d in out["numeric"].items():
        print(k, {a: d[a] for a in ("min", "p10", "p50", "p90", "max")})


def sheet(root, out, n=20, seed=0, split="train", cols=4, tile_w=640):
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    tops = sorted(glob.glob(os.path.join(root, "labels", split, "top_*.txt")))
    wrs = sorted(glob.glob(os.path.join(root, "labels", split, "wrist_*.txt")))
    # prefer images with many / rare classes
    def score(p):
        cls = [int(l.split()[0]) for l in open(p) if l.strip()]
        return len(set(cls)) + 2 * sum(c in (1, 2, 4, 5, 7, 8) for c in set(cls)) + rng.random()
    pick = sorted(rng.sample(tops, min(len(tops), 6 * n)), key=score)[-(n // 2):] + \
        sorted(rng.sample(wrs, min(len(wrs), 6 * n)), key=score)[-(n - n // 2):]
    tiles = []
    for lp in pick:
        name = os.path.splitext(os.path.basename(lp))[0]
        im = Image.open(os.path.join(root, "images", split, name + ".jpg")).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im, "RGBA")
        for ln in open(lp):
            v = ln.split()
            if not v:
                continue
            c = int(v[0])
            pts = [(float(v[i]) * W, float(v[i + 1]) * H) for i in range(1, len(v), 2)]
            col = COLORS[c]
            d.polygon(pts, outline=col + (255,), fill=col + (50,))
            d.line(pts + [pts[0]], fill=col + (255,), width=3 if W > 700 else 2)
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            tx, ty = min(xs), max(min(ys) - 22, 0)
            d.rectangle((tx, ty, tx + 9 * len(CLASSES[c]) + 6, ty + 20), fill=(0, 0, 0, 170))
            d.text((tx + 3, ty + 3), CLASSES[c], fill=col + (255,))
        pl = os.path.join(root, "pose", "labels", split, name + ".txt")
        if os.path.exists(pl):  # keypoints: vessels k0 bottom (cyan) -> k1 rim (magenta); basket corners 0-3
            for ln in open(pl):
                v = ln.split()
                if not v:
                    continue
                c = int(v[0])
                k = [(float(v[5 + 3 * i]) * W, float(v[6 + 3 * i]) * H, int(float(v[7 + 3 * i]))) for i in range(4)]
                if c < 6:
                    if k[0][2] and k[1][2]:
                        d.line((k[0][0], k[0][1], k[1][0], k[1][1]), fill=(255, 255, 255, 255), width=2)
                    for (x, y, vis), col in zip(k[:2], ((0, 255, 255), (255, 0, 255))):
                        if vis:
                            r = 6 if vis == 2 else 4
                            d.ellipse((x - r, y - r, x + r, y + r), fill=col + (255,) if vis == 2 else None, outline=col + (255,), width=2)
                else:
                    for i, (x, y, vis) in enumerate(k):
                        if vis:
                            d.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(255, 255, 255, 255), width=2)
                            d.text((x + 6, y - 6), str(i), fill=(255, 255, 255, 255))
        d.rectangle((0, 0, 9 * len(name) + 8, 18), fill=(0, 0, 0, 170))
        d.text((4, 3), name, fill=(255, 255, 255))
        s = tile_w / W
        tiles.append(im.resize((tile_w, int(H * s))))
    th = max(t.size[1] for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * th), (40, 40, 40))
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % cols) * tile_w, (k // cols) * th))
    canvas.save(out)
    print(f"sheet {out}: {len(tiles)} images ({len(tiles) - (n - n // 2)} top)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "sheet", "vars"))
    ap.add_argument("root")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--min-px", type=int, default=150)
    ap.add_argument("--keep-ambiguous", action="store_true")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.root, a.min_px, a.keep_ambiguous)
        variables(a.root)
    elif a.cmd == "vars":
        variables(a.root)
    else:
        sheet(a.root, a.out or os.path.join(a.root, "contact_sheet.png"), a.n, a.seed, a.split)
    sys.exit(0)
