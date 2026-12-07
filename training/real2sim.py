"""real2sim.py <src dir> <dst dir> <ep id>...: real episodes -> the model (sim) convention, same npz layout (real_adapter.py)."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))  # rl.py here, real_adapter.py in the repo root
import rl, real_adapter as adapter
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
for ep in sys.argv[3:]:
    z = rl.load(f"{src}/ep_real_{ep}.npz")
    s14 = adapter.real_to_model_state(np.concatenate([z["state"], z["state_slide"]], 1))
    a14 = adapter.real_to_model_action(np.concatenate([z["action"], z["slide"]], 1))
    back = adapter.model_to_real_action(a14); assert np.abs(back - np.concatenate([z["action"], z["slide"]], 1)).max() < 1e-5
    out = dict(z); out.update(state=s14[:, :12], state_slide=s14[:, 12:], action=a14[:, :12], action_env=a14[:, :12], slide=a14[:, 12:])
    np.savez(f"{dst}/ep_real_{ep}.npz", **out)
    print("converted", ep, s14.shape, "grip state range", s14[:, [5, 11]].min().round(3), s14[:, [5, 11]].max().round(3), flush=True)
print("REAL2SIM_DONE")
