#!/bin/bash
# smoke4.sh: stage-4 (CFG policy training) smoke test with RANDOM advantage labels (tag smokeadv) on the 80-episode
# held-out repo: checks the model build from converted mixH, the data path and the step time. Nothing from it is kept.
D=/home/USER/v4w/lerobot_rc/so101_rc_eval; C=/home/USER/ext/RLinf/examples/offline_rl/config
cd /home/USER/ext/RLinf; source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
python - <<PYEOF
import pandas as pd, numpy as np
r = pd.read_parquet("$D/meta/returns_fail1800.parquet", columns=["episode_index", "frame_index"])
r["advantage"] = np.random.default_rng(0).random(len(r)) < 0.3
r.to_parquet("$D/meta/advantages_smokeadv.parquet"); print("fake advantages", len(r), r["advantage"].mean())
PYEOF
python - <<PYEOF
s = open("$C/v4_recap_cfg.yaml").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
rep('''    - dataset_path: "/home/USER/v4w/lerobot/so101_mixK"
      type: "sft"
      weight: 1.0
    - dataset_path: "/home/USER/v4w/lerobot_rc/so101_rc"
''', '''    - dataset_path: "$D"
''')
rep('advantage_tag: "fail1800_N30_q30"', 'advantage_tag: "smokeadv"')
rep('max_steps: 30000', 'max_steps: ${STEPS:-12}'); rep('save_interval: 3000', 'save_interval: ${STEPS:-12}')
rep('experiment_name: "cfg_sft"', 'experiment_name: "cfg_smoke"')
open("$C/v4_recap_cfg_smoke.yaml", "w").write(s)
PYEOF
bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh v4_recap_cfg_smoke
echo SMOKE4_EXIT $?
