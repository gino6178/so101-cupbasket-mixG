# uniform weight average ("model soup", Wortsman et al. 2022) of openpi params checkpoints with the same base
# usage: soup.py <out ckpt dir> <ckpt dir> <ckpt dir> ...   (each has params/ + assets/)
import sys, pathlib, shutil, numpy as np, jax, orbax.checkpoint as ocp
from openpi.models import model as _model
out = pathlib.Path(sys.argv[1]); cks = [pathlib.Path(p) for p in sys.argv[2:]]
ps = [_model.restore_params(c / "params", restore_type=np.ndarray) for c in cks]
def avg(*xs):
    return (sum(x.astype(np.float32) for x in xs) / len(xs)).astype(xs[0].dtype)
soup = jax.tree.map(avg, *ps)
d = [float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean()) for a, b in zip(jax.tree.leaves(ps[0]), jax.tree.leaves(ps[1]))]
print("leaves", len(d), "mean |C-E|", np.mean(d), "dtype", jax.tree.leaves(soup)[0].dtype)
out.mkdir(parents=True, exist_ok=True)
ocp.PyTreeCheckpointer().save((out / "params").resolve(), {"params": soup})
shutil.copytree(cks[0] / "assets", out / "assets", dirs_exist_ok=True)
print("SOUP_SAVED", out)
