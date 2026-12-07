"""leak.py <mode> [n]: RSS growth of the LeRobot video decode path used by RLinf's compute_advantages (per-sample VideoDecoder).
mode: ds (LeRobotDataset[idx], torchcodec default) | pyav (LeRobotDataset video_backend=pyav) | raw (decode_video_frames_torchcodec only)"""
import sys, os, gc, glob, time, psutil, torch
mode = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
P = psutil.Process()
rss = lambda: P.memory_info().rss / 2**20
d = "/home/USER/v4w/lerobot_rc/so101_rc_eval"
t0 = time.time()
if mode in ("ds", "pyav"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(d, download_videos=False, **({"video_backend": "pyav"} if mode == "pyav" else {}))
    print("backend", ds.video_backend, "len", len(ds))
    f = lambda i: ds[i]
else:
    from lerobot.datasets.video_utils import decode_video_frames_torchcodec
    vids = sorted(glob.glob(d + "/videos/**/*.mp4", recursive=True))
    print(len(vids), "videos")
    f = lambda i: decode_video_frames_torchcodec(vids[(i // 300) % len(vids)], [(i % 300) / 30.0], 1e-2)
r0 = None
for i in range(n):
    f(i)
    if i == 200: r0 = rss()
    if i % 500 == 0 and i: print(i, f"rss {rss():.0f} MB", f"{(time.time()-t0)/i*1000:.1f} ms/it", flush=True)
print(mode, f"growth {(rss() - r0) / (n - 200) * 1024:.1f} KB/sample", flush=True)
