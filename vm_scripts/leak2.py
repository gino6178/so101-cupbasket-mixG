"""leak2.py <mode> [n]: does gc / malloc_trim recover the torchcodec per-decoder growth? mode: none | gc | trim | both"""
import sys, gc, glob, time, ctypes, psutil
from lerobot.datasets.video_utils import decode_video_frames_torchcodec
mode = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
libc = ctypes.CDLL("libc.so.6"); P = psutil.Process(); rss = lambda: P.memory_info().rss / 2**20
vids = sorted(glob.glob("/home/USER/v4w/lerobot_rc/so101_rc_eval/videos/**/*.mp4", recursive=True))
for i in range(n):
    decode_video_frames_torchcodec(vids[(i // 300) % len(vids)], [(i % 300) / 30.0], 1e-2)
    if i % 100 == 99:
        if mode in ("gc", "both"): gc.collect()
        if mode in ("trim", "both"): libc.malloc_trim(0)
    if i == 200: r0 = rss()
print(mode, f"rss {rss():.0f} MB growth {(rss() - r0) / (n - 200) * 1024:.1f} KB/decode, gc objects {len(gc.get_objects())}", flush=True)
