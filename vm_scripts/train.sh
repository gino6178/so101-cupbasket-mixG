#!/bin/bash
# train.sh <exp> [KEY=VAL...]: pi05_so101_coord fine-tune on this VM's H100 (env NV_REPO / NV_STEPS / NV_BATCH / NV_LR)
exp=$1; shift
for kv in "$@"; do export "$kv"; done
cd /home/USER/v4w/openpi
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMF:-0.92} PYTHONUNBUFFERED=1
setsid nohup .venv/bin/python scripts/train.py pi05_so101_coord --exp-name=$exp --overwrite > /home/USER/train_$exp.log 2>&1 < /dev/null &
echo "train $exp launched"
