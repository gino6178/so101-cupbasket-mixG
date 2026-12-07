#!/bin/bash
# smoke1.sh: stage-1 (returns) + ValueDataset sample on the first fully converted rollout repo
cd /home/USER/ext/RLinf; source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface CUDA_VISIBLE_DEVICES=
R=$(dirname $(dirname $(ls /home/USER/v4w/lerobot_rc/so101_rc_w*_p0/meta/recap_src.jsonl | head -1))); echo REPO $R
python - <<PY
import pyarrow.parquet as pq, glob, json
fs = sorted(glob.glob("$R/data/chunk-000/*.parquet")); t = pq.read_table(fs[0])
print(t.schema.field("is_success"), t.column("is_success").to_pylist()[-1], len(fs))
L = [json.loads(l) for l in open("$R/meta/recap_src.jsonl")]; print(L[:2]); print(sum(r["ok"] for r in L), "ok of", len(L), "frames", sum(r["len"] for r in L))
s = open("examples/offline_rl/config/v4_recap_returns.yaml").read()
a = s.index("  train_data_paths:"); b = s.index("  dataset_type:")
s = s[:a] + "  train_data_paths:\n    - dataset_path: $R\n      type: rollout\n  eval_data_paths: []\n\n" + s[b:]
open("examples/offline_rl/config/v4_recap_returns_smoke.yaml", "w").write(s.replace('tag: "fail1800"', 'tag: "smoke"'))
PY
bash examples/offline_rl/advantage_labeling/recap/process/run_compute_returns.sh v4_recap_returns_smoke 2>&1 | tail -12
python - <<PY
import pyarrow.parquet as pq, numpy as np
t = pq.read_table("$R/meta/returns_smoke.parquet").to_pandas(); print(t.columns.tolist(), len(t))
g = t.groupby("episode_index")["return"].agg(["first", "last", "size"]); print(g.head(8))
import sys; sys.path.insert(0, "/home/USER/ext/RLinf")
from rlinf.data.datasets.recap.value_dataset import ValueDataset
ds = ValueDataset("$R", robot_type="so101_v4", model_type="pi05", action_horizon=10, action_dim=14, tag="smoke")
s = ds[100]; print(len(ds), {k: (v.shape, v.dtype, float(v.min()), float(v.max())) for k, v in s["images"].items()}, repr(s["prompt"])[:120], s["target_values"])
PY
