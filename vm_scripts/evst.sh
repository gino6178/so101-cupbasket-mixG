#!/bin/bash
# evst.sh tag...: progress of v4rec evals (episodes, ok, mean t, contact)
P=/home/USER/v4w/IsaacLabTutorial/.venv/bin/python
for t in "$@"; do
  f=~/v4w/wx/v4rec_$t/episodes.jsonl
  [ -f $f ] || { echo "$t: none yet; $(grep -a -E 'Traceback|WX_EXIT' ~/v4w/wx/v4rec_$t.log | tail -1)"; continue; }
  $P - $f $t <<'PY'
import json,sys,numpy as np
E=[json.loads(l) for l in open(sys.argv[1])]
ok=np.array([e["ok"] for e in E]); t=np.array([e["t"] for e in E]); mc=np.array([e.get("minclr",9) for e in E])
print(f"{sys.argv[2]}: n={len(E)} succ={ok.mean():.3f} t_ok={t[ok].mean() if ok.any() else 0:.1f} contact={(mc<0).mean():.3f} near2cm={(mc<0.02).mean():.3f} minclr_med={np.median(mc):.3f}")
PY
done
