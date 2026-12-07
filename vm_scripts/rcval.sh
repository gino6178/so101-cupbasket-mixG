#!/bin/bash
# rcval.sh [extra hydra overrides]: RECAP stage 2 (value model SFT) via RLinf's own run script, detached.
cd /home/USER/ext/RLinf; source .venv/bin/activate
# glibc keeps freed torchcodec frame buffers (0.3 MB per decoded frame, every loader worker) -> OOM on 920 GB; return them to the OS
export MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
setsid nohup bash examples/offline_rl/advantage_labeling/recap/run_value_sft.sh v4_recap_value "$@" > /home/USER/rcval.log 2>&1 < /dev/null &
echo "value sft launched"
