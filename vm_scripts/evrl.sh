#!/bin/bash
# evrl.sh <name> <gpu> <shard s7|s5|s6|s7b> [ckpt_path]: one shard of the standard 320 fixed-sim eval episodes through the
# official RLinf eval (evaluations/eval_embodied_agent.py) with a PyTorch pi0.5 (default: converted mixH; ckpt_path = an
# RLinf PPO checkpoint .../global_step_N/actor/model_state_dict/full_weights.pt). Results: the sim's own
# ~/v4w/wx/v4rec_rl_<name>_<shard>_*/episodes.jsonl (the sim stops when its list is done; RLinf then errors out, expected).
# EVX="k=v ..." = extra Hydra overrides, e.g. for a RECAP CFG model: rollout.model.model_type=cfg_model +rollout.model.openpi.action_chunk=10 ...
name=$1; g=$2; sh=$3; ck=${4:-}
# The adapter requires every env row to stay active: when the scene list runs out the eval aborts and the episodes still
# in flight are lost (49 of 64 finished). So each shard gets 32 spare scenes; only the standard ones are counted
# (s5 / s6: ep < 64; s7: the first 96 ids of two7.json).
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:128])))")
case $sh in s7|s7b) EX="\"V4_EP_LIST=$LIST\",\"SEED=7\",\"V4_SEED=7\""; ST=17500;; s5) EX="\"V4_EPISODES=96\",\"SEED=5\",\"V4_SEED=5\""; ST=13500;; s6) EX="\"V4_EPISODES=96\",\"SEED=6\",\"V4_SEED=6\""; ST=13500;; esac
cd /home/USER/ext/RLinf; source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp RAY_TMPDIR=/tmp/ray_ev$g HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export EMBODIED_PATH=/home/USER/ext/RLinf/examples/embodiment PYTHONPATH=/home/USER/ext/RLinf
# one EnvGroup + one rollout worker on GPU $g (the stock config places them on all GPUs: 4 sims x 4 envs, each repeating the list)
sed "s/env,rollout: all/env,rollout: $g/" examples/embodiment/config/v4_cupbasket_eval_openpi_pi05.yaml > examples/embodiment/config/v4_eval_g$g.yaml
mkdir -p /tmp/ray_ev$g logs/eval/${name}_$sh
setsid nohup python evaluations/eval_embodied_agent.py --config-path $EMBODIED_PATH/config/ --config-name v4_eval_g$g \
  runner.logger.log_path=/home/USER/ext/RLinf/logs/eval/${name}_$sh runner.logger.experiment_name=${name}_$sh \
  rollout.model.model_path=/home/USER/v4w/ckpt_torch/pi05_mixH_5999 ${ck:+runner.ckpt_path=$ck} \
  env.eval.total_num_envs=16 env.eval.max_steps_per_rollout_epoch=$ST env.eval.init_params.tag=${name}_$sh ${EVX:-} \
  "env.eval.init_params.extra=[\"BITIDY_CB_SUBSTEPS=8\",$EX]" > /home/USER/rl_${name}_$sh.log 2>&1 < /dev/null &
echo "evrl ${name}_$sh on gpu $g launched"
