"""strip_vh.py <in full_weights.pt> <out>: drop the PPO value head so RLinf's eval model (Pi0Eval, no value head) can load an RL checkpoint."""
import sys, torch
d = torch.load(sys.argv[1], map_location="cpu")
k = [x for x in d if x.startswith("value_head")]
for x in k: d.pop(x)
torch.save(d, sys.argv[2]); print("STRIPPED", len(k), "keys; left", len(d))
