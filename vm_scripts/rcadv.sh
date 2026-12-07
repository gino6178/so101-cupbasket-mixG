#!/bin/bash
# rcadv.sh <value ckpt (.pt or dir)> [config=v4_recap_adv] [extra overrides]: RECAP stage 3 via RLinf's own run script, detached.
ck=$1; cfg=${2:-v4_recap_adv}; shift 2 2>/dev/null
ulimit -n 1048576 2>/dev/null || ulimit -n $(ulimit -Hn)  # dataloader workers: "Too many open files" at the default 1024
cd /home/USER/ext/RLinf; source .venv/bin/activate
# glibc keeps freed torchcodec frame buffers (0.3 MB per decoded frame, every loader worker) -> OOM on 920 GB; return them to the OS
export MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
export TMPDIR=/home/USER/v4w/tmp HF_HOME=/home/USER/.cache/huggingface PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
setsid nohup bash examples/offline_rl/advantage_labeling/recap/process/run_compute_advantages.sh $cfg --nproc 4 advantage.value_checkpoint=$ck "$@" > /home/USER/rcadv_$cfg.log 2>&1 < /dev/null &
echo "advantages launched ($cfg)"
