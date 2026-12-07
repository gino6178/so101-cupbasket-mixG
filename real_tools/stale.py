import sys, os, io, glob, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl
from PIL import Image
for f in sorted(glob.glob(sys.argv[1] + "/ep_*.npz"))[:int(sys.argv[2])]:
    z = rl.load(f); out = []
    for key in ("jpeg_top", "jpeg_wl"):
        fr = [np.asarray(Image.open(io.BytesIO(bytes(z[key][i]))).convert("L"), np.float32) for i in range(8)]
        out.append(" ".join(f"{np.abs(fr[i + 1] - fr[i]).mean():5.1f}" for i in range(7)))
    print(os.path.basename(f)[-22:], "top diff f0->f1..f6->f7:", out[0], "| wristL:", out[1])
