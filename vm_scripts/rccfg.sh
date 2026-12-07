#!/bin/bash
# rccfg.sh [config=v4_recap_cfg] [extra overrides]: RECAP stage 4 (CFG policy training) via RLinf's own run script, detached,
# plus the checkpoint pruner (keeps weight-only checkpoints, see ckprune.sh).
cfg=${1:-v4_recap_cfg}; shift 1 2>/dev/null
ulimit -n 1048576 2>/dev/null || ulimit -n $(ulimit -Hn)
cd /home/USER/ext/RLinf; source .venv/bin/activate
# glibc keeps freed torchcodec frame buffers (0.3 MB per decoded frame, every loader worker) -> OOM on 920 GB; return them to the OS
export MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
setsid nohup bash examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh $cfg "$@" > /home/USER/rccfg.log 2>&1 < /dev/null &
sleep 20
D=$(ls -dt /home/USER/ext/RLinf/logs/cfg_rl/${cfg}-* | head -1)
setsid nohup bash /home/USER/ckprune.sh $D ${KEEP:-1} > /home/USER/ckprune.log 2>&1 < /dev/null &
echo "cfg training launched, log dir $D"
