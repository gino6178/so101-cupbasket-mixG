#!/bin/bash
# rlrun.sh <name> [hydra overrides...]: launch RLinf v4_cupbasket_ppo_openpi_pi05 on this VM (detached), log ~/rl_<name>.log
name=$1; shift
cd /home/USER/ext/RLinf
source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp RAY_TMPDIR=/tmp/ray_rl HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1
mkdir -p /tmp/ray_rl
setsid nohup bash examples/embodiment/run_embodiment.sh ${CFG:-v4_cupbasket_ppo_openpi_pi05} \
  runner.logger.experiment_name=$name "$@" > /home/USER/rl_$name.log 2>&1 < /dev/null &
echo "rl $name launched"
