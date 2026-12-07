"""safe loader: object arrays are unpickled with a whitelist (numpy array reconstruction + bytes only)."""
import io, json, pickle, zipfile, numpy as np
from numpy.lib import format as nf
OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
      ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}
class U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in OK:
            return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")
def load(p):
    out = {}
    with zipfile.ZipFile(p) as zf:
        for nm in zf.namelist():
            f = io.BytesIO(zf.read(nm))
            ver = nf.read_magic(f)
            shape, fo, dt = nf.read_array_header_1_0(f) if ver == (1, 0) else nf.read_array_header_2_0(f)
            k = nm[:-4]
            if dt.hasobject:
                out[k] = U(f).load()
            else:
                f.seek(0); out[k] = np.load(f, allow_pickle=False)
    return out
def meta(z):
    return json.loads(str(z["meta"]))
