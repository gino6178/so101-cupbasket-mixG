#!/bin/bash
# serve.sh <ckpt dir> <port> [mem frac]: pi0.5 batched server on this VM's GPU (shared with Isaac)
cd /home/USER/v4w/openpi
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp XLA_PYTHON_CLIENT_MEM_FRACTION=${3:-0.3}
pkill -f "[s]erve_batch.py.*--port $2"
setsid nohup .venv/bin/python /home/USER/v4w/repo/sim/vla/serve_batch.py --config ${CFG:-pi05_so101_cupbasket_slide} --dir $1 \
  --port $2 --max-batch 16 --warmup 1,4,8,16 > /home/USER/serve$2.log 2>&1 < /dev/null &
echo started
