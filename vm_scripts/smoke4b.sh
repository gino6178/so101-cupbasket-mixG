#!/bin/bash
# smoke4b.sh <num_workers> <micro_batch> [steps=8]: step-time probe of stage 4 (random labels, 80-episode repo, no checkpoint saved)
NW=$1; MB=$2; ST=${3:-8}; C=/home/USER/ext/RLinf/examples/offline_rl/config
cd /home/USER/ext/RLinf; source .venv/bin/activate
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
sed -e "s/^  num_workers: 8/  num_workers: $NW/" -e "s/micro_batch_size: 32/micro_batch_size: $MB/" -e "s/max_steps: [0-9]*/max_steps: $ST/" \
    -e "s/save_interval: [0-9]*/save_interval: 100000/" $C/v4_recap_cfg_smoke.yaml > $C/v4_recap_cfg_smoke2.yaml
grep -E "num_workers|micro_batch|max_steps|save_interval" $C/v4_recap_cfg_smoke2.yaml
bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh v4_recap_cfg_smoke2 2>&1 | grep -a -E "Global Step|Traceback|Error|rror:" | cut -c1-130
echo SMOKE4B_EXIT nw=$NW mb=$MB
