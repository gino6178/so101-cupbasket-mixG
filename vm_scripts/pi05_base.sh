#!/bin/bash
# pi0.5 baseline (colleague ckpt v4_slide/29999): server + Isaac closed loop, seed 42, 8 eps basket + 8 eps rack
export PATH=$HOME/.local/bin:$PATH
cd ~/v4w/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 setsid nohup .venv/bin/python ~/v4w/repo/sim/vla/serve_batch.py --config pi05_so101_cupbasket_slide \
  --dir /home/USER/v4w/ckpt/29999 --port 8101 --max-batch 8 --warmup 8 > ~/v4w/wx/serve8101.log 2>&1 < /dev/null &
until grep -q "SERVE_BATCH_READY\|Traceback" ~/v4w/wx/serve8101.log; do sleep 10; done
tail -2 ~/v4w/wx/serve8101.log
for rack in 0 1; do
  bash ~/v4go.sh v4rec pi05_r$rack V4_REC=0 V4_POLICY=127.0.0.1:8101 V4_POL_K=10 V4_VIDEO=0 WX_N=8 V4_EPISODES=8 SEED=42 V4_SEED=42 \
    BITIDY_CB_RACK=$rack WX_CAMS=1 WX_TOP_POSE=D435 WX_REAL=1
  grep -a "V4_SUMMARY" ~/v4w/wx/v4rec_pi05_r$rack.log | tail -1
done
echo PI05_BASE_DONE
