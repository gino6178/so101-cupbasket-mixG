"""Merge LeRobot v2.1 dataset parts (convert_to_lerobot.py in batches: so101_cupbasket_sim_p0, _p1, ...) into one.

  uv run python merge_lerobot.py --root ~/lerobot --parts 'so101_cupbasket_sim_p*' --out so101_cupbasket_sim [--move]

Episodes are renumbered in part order, the global frame ``index`` shifted, tasks re-indexed by their text; parquet
files are rewritten, videos copied (or moved with --move), meta/{info,episodes,tasks,episodes_stats} rebuilt.
"""

import argparse
import glob
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def wl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def col_stats(v):
    v = np.asarray(v, np.float64).reshape(-1, 1)
    return {"min": v.min(0).tolist(), "max": v.max(0).tolist(), "mean": v.mean(0).tolist(), "std": v.std(0).tolist(),
            "count": [len(v)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--parts", default="so101_cupbasket_sim_p*")
    ap.add_argument("--out", default="so101_cupbasket_sim")
    ap.add_argument("--move", action="store_true")
    ap.add_argument("--link", action="store_true")  # nvcomp-hires: hard-link the videos (no extra disk)
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    parts = sorted(glob.glob(os.path.join(root, a.parts)), key=lambda p: int(p.rsplit("_p", 1)[-1]))
    out = os.path.join(root, a.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    os.makedirs(os.path.join(out, "meta"))
    info0 = json.load(open(os.path.join(parts[0], "meta", "info.json")))
    cs = info0["chunks_size"]
    vkeys = [k for k, v in info0["features"].items() if v["dtype"] == "video"]
    tasks: dict[str, int] = {}
    eps_out, stats_out = [], []
    ep_off = frame_off = 0
    for part in parts:
        info = json.load(open(os.path.join(part, "meta", "info.json")))
        ptasks = {r["task_index"]: r["task"] for r in jl(os.path.join(part, "meta", "tasks.jsonl"))}
        pstats = {r["episode_index"]: r["stats"] for r in jl(os.path.join(part, "meta", "episodes_stats.jsonl"))}
        for ep in jl(os.path.join(part, "meta", "episodes.jsonl")):
            e = ep["episode_index"]
            ne = ep_off + e
            src = os.path.join(part, info["data_path"].format(episode_chunk=e // info["chunks_size"], episode_index=e))
            t = pq.read_table(src)
            n = t.num_rows
            tidx = [tasks.setdefault(ptasks[int(i)], len(tasks)) for i in t.column("task_index").to_pylist()]
            cols = {c: t.column(c) for c in t.column_names}
            cols["episode_index"] = pa.array(np.full(n, ne, np.int64))
            cols["index"] = pa.array(np.asarray(t.column("index").to_pylist(), np.int64) - min(t.column("index").to_pylist()) + frame_off)
            cols["task_index"] = pa.array(np.asarray(tidx, np.int64))
            dst = os.path.join(out, info0["data_path"].format(episode_chunk=ne // cs, episode_index=ne))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            pq.write_table(pa.table(cols, schema=t.schema), dst)
            for k in vkeys:
                vs = os.path.join(part, info["video_path"].format(episode_chunk=e // info["chunks_size"], video_key=k, episode_index=e))
                vd = os.path.join(out, info0["video_path"].format(episode_chunk=ne // cs, video_key=k, episode_index=ne))
                os.makedirs(os.path.dirname(vd), exist_ok=True)
                (os.link if a.link else shutil.move if a.move else shutil.copy2)(os.path.realpath(vs) if a.link else vs, vd)
            eps_out.append({**ep, "episode_index": ne})
            st = pstats[e]
            st["episode_index"] = col_stats(cols["episode_index"].to_numpy())
            st["index"] = col_stats(cols["index"].to_numpy())
            st["task_index"] = col_stats(cols["task_index"].to_numpy())
            stats_out.append({"episode_index": ne, "stats": st})
            frame_off += n
        ep_off += info["total_episodes"]
        print(f"{os.path.basename(part)}: {info['total_episodes']} episodes -> total {ep_off} episodes, {frame_off} frames", flush=True)
    info0.update(total_episodes=ep_off, total_frames=frame_off, total_tasks=len(tasks), total_videos=ep_off * len(vkeys),
                 total_chunks=(ep_off + cs - 1) // cs, splits={"train": f"0:{ep_off}"})
    json.dump(info0, open(os.path.join(out, "meta", "info.json"), "w"), indent=4)
    wl(os.path.join(out, "meta", "episodes.jsonl"), eps_out)
    wl(os.path.join(out, "meta", "tasks.jsonl"), [{"task_index": i, "task": t} for t, i in sorted(tasks.items(), key=lambda x: x[1])])
    wl(os.path.join(out, "meta", "episodes_stats.jsonl"), stats_out)
    print(f"MERGE_DONE {out}: {ep_off} episodes, {frame_off} frames, {len(tasks)} tasks", flush=True)


if __name__ == "__main__":
    main()
