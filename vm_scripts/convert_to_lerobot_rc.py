"""[RLinf RECAP copy 12/4: + per-frame is_success (episode outcome; RLinf compute_returns reads it), --src-log meta/recap_src.jsonl] Recorded sim episodes (``vla_record``: ep_*.npz) -> a LeRobot dataset for openpi (pi0.5) fine-tuning.

Run inside the openpi environment (its pinned lerobot):
  uv run python convert_to_lerobot.py --src ~/wx/vla --repo so101_cupbasket_sim [--drop-perturbed] [--max N]

Features (30 fps, robot_type so101_bimanual):
  observation.images.top          320 x 180 RGB (D435)
  observation.images.wrist_left   224 x 168 RGB
  observation.images.wrist_right  224 x 168 RGB
  observation.state               12 joint positions (left: pan, lift, elbow, wrist_flex, wrist_roll, gripper; right same)
  action                          12 absolute joint targets (same order)
  task                            the episode's English instruction
V4 episodes (oracle_cup_basket_v4, slide-rail arms: npz keys state_slide / slide) give 14 dims instead: the 12 above +
the left / right slide carriage position (m, robot +x), measured in the state, commanded in the action. --slide auto
(default) takes the layout from the first file; a repo holds one layout only (a 14-dim file in a 12-dim repo is refused).
openpi: train 14-dim repos with the pi05_so101_cupbasket_slide config (sim/vla/openpi/config_append.py).
Perturbed steps (failure injection) are kept by default with the ORACLE's action as label (DAgger-style: the images show
the injected motion, the label says what to do about it), so action chunks stay continuous in time; --drop-perturbed
cuts them out instead (V4 recovery episodes, whose perturbed labels are wrong: always use it - the episode is split
at the cut, each kept run its own episode). Real teleop episodes recorded with
LeRobot in the same feature layout can be appended to the same repo later (co-training).
"""

import argparse
import glob
import io
import json
import os

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--repo", default="so101_cupbasket_sim")
    ap.add_argument("--root", default=None, help="dataset root (default: LeRobot's HF_LEROBOT_HOME/<repo>)")
    ap.add_argument("--drop-perturbed", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--video", type=int, default=1)
    ap.add_argument("--slide", choices=("auto", "0", "1"), default="auto", help="14-dim state / action with the slide rails")
    ap.add_argument("--min-seg", type=int, default=30, help="shortest kept run (frames) saved as an episode")
    ap.add_argument("--ok-only", type=int, default=1, help="skip episodes whose meta says ok=False")
    ap.add_argument("--src-log", type=int, default=1, help="RECAP glue: write meta/recap_src.jsonl (episode -> npz, ok, takeover)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.src), "**", "ep_*.npz"), recursive=True))
    if a.max:
        files = files[: a.max]
    if not files:
        raise SystemExit(f"no ep_*.npz under {a.src}")
    slide = ("slide" in np.load(files[0], allow_pickle=True).files) if a.slide == "auto" else a.slide == "1"
    dim = 14 if slide else 12
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    kind = "video" if a.video else "image"
    feats = {
        "observation.images.top": {"dtype": kind, "shape": (180, 320, 3), "names": ["height", "width", "channel"]},
        "observation.images.wrist_left": {"dtype": kind, "shape": (168, 224, 3), "names": ["height", "width", "channel"]},
        "observation.images.wrist_right": {"dtype": kind, "shape": (168, 224, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (dim,), "names": ["state"]},
        "action": {"dtype": "float32", "shape": (dim,), "names": ["action"]},
        "is_success": {"dtype": "bool", "shape": (1,), "names": None},
    }
    kw = {"root": a.root} if a.root else {}
    ds = LeRobotDataset.create(repo_id=a.repo, fps=30, robot_type="so101_bimanual", features=feats,
                               image_writer_threads=4, image_writer_processes=0, **kw)
    stats = {"episodes": 0, "frames": 0, "recovery": 0, "dropped_steps": 0, "skipped_not_ok": 0, "split": 0, "dim": dim}
    src_log = []
    dec = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))  # noqa: E731
    for f in files:
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        if a.ok_only and meta.get("ok") is False:
            stats["skipped_not_ok"] += 1
            continue
        state, action = z["state"], z["action"]
        if slide:
            if "slide" not in z.files:
                raise SystemExit(f"{f}: no slide keys, but this repo is 14-dim (convert 12-dim files into another repo)")
            state = np.concatenate([state, z["state_slide"]], 1)
            action = np.concatenate([action, z["slide"]], 1)
        keep = ~z["perturbed"] if a.drop_perturbed else np.ones(len(z["state"]), bool)
        # V4 recovery episodes (--drop-perturbed): the perturbed frames carry wrong labels (an offset grasp), so the
        # episode is split there - every kept run of >= --min-seg frames becomes its own episode (no time jump inside
        # an action chunk); the run after the cut starts from the failed state and shows the recovery
        segs, i0 = [], None
        for i, k_ in enumerate(np.r_[keep, False]):
            if k_ and i0 is None:
                i0 = i
            elif not k_ and i0 is not None:
                segs.append((i0, i))
                i0 = None
        segs = [(u, v) for u, v in segs if v - u >= a.min_seg]
        for u, v in segs:
            for i in range(u, v):
                ds.add_frame({
                    "observation.images.top": dec(z["jpeg_top"][i]),
                    "observation.images.wrist_left": dec(z["jpeg_wl"][i]),
                    "observation.images.wrist_right": dec(z["jpeg_wr"][i]),
                    "observation.state": state[i].astype(np.float32),
                    "action": action[i].astype(np.float32),
                    "is_success": np.array([bool(meta.get("ok", True))]),
                    "task": meta["task"],
                })
            ds.save_episode()
            src_log.append({"episode_index": stats["episodes"], "file": os.path.basename(f), "ok": bool(meta.get("ok", True)),
                            "failure": meta.get("failure", "none"), "takeover": meta.get("takeover") is not None,
                            "len": v - u})
            stats["episodes"] += 1
            stats["frames"] += v - u
        stats["split"] += max(0, len(segs) - 1)
        stats["dropped_steps"] += int(len(keep) - sum(v - u for u, v in segs))
        stats["recovery"] += meta.get("failure", "none") != "none"
        if stats["episodes"] % 50 == 0:
            print(stats, flush=True)
    if a.src_log:
        with open(os.path.join(ds.root, "meta", "recap_src.jsonl"), "w") as fo:
            for row in src_log:
                fo.write(json.dumps(row) + chr(10))
    print("LEROBOT_DONE", stats, flush=True)


if __name__ == "__main__":
    main()
