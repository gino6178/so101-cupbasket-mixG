"""tbdump.py <tensorboard dir> [substr]: last values of scalar tags (eval/* fully, train/* every 500 steps)."""
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload()
sub = sys.argv[2] if len(sys.argv) > 2 else ""
for t in sorted(ea.Tags()["scalars"]):
    if sub not in t: continue
    ev = ea.Scalars(t)
    if "eval" in t or "val" in t.split("/")[0]:
        print(t, " ".join(f"{e.step}:{e.value:.4g}" for e in ev[-12:]))
    else:
        print(t, f"n={len(ev)}", " ".join(f"{e.step}:{e.value:.4g}" for e in ev[::max(1, len(ev)//8)][-9:]), f"last {ev[-1].step}:{ev[-1].value:.4g}")
