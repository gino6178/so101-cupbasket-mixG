"""Contact sheet of an mp4: python -m sim.mj.sheet in.mp4 out.jpg [n=12]."""
import sys
import imageio.v2 as iio
import numpy as np

r = iio.get_reader(sys.argv[1]); fr = [f for f in r]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
idx = np.linspace(0, len(fr) - 1, n).astype(int); ims = [fr[i] for i in idx]
cols = 4; rows = [np.hstack(ims[k:k + cols]) for k in range(0, n, cols)]
iio.imwrite(sys.argv[2], np.vstack(rows)); print(sys.argv[2], len(fr))
