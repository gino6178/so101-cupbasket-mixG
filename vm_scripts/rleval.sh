#!/bin/bash
# rleval.sh <name> [hydra overrides...]: RLinf eval-only (evaluations/eval_embodied_agent.py) of v4_cupbasket_eval_openpi_pi05
name=$1; shift
cd /home/USER/ext/RLinf
source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp RAY_TMPDIR=/tmp/ray_rl HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export EMBODIED_PATH=/home/USER/ext/RLinf/examples/embodiment PYTHONPATH=/home/USER/ext/RLinf
mkdir -p /tmp/ray_rl logs/eval/$name
setsid nohup python evaluations/eval_embodied_agent.py --config-path $EMBODIED_PATH/config/ \
  --config-name ${CFG:-v4_cupbasket_eval_openpi_pi05} runner.logger.log_path=/home/USER/ext/RLinf/logs/eval/$name \
  runner.logger.experiment_name=$name "$@" > /home/USER/rl_$name.log 2>&1 < /dev/null &
echo "rleval $name launched"
