#!/bin/bash
# eval_ft.sh <exp> <tag> [port]: wait for pi05_so101_coord training <exp> to exit, serve its last ckpt, run the
# same 64-scene v4rec eval as pi05m/coordM/tokM (SEED=5, basket mode), print evst2 summary.
exp=$1; tag=$2; port=${3:-8102}
while pgrep -f "[s]cripts/train.py pi05_so101_coord --exp-name=$exp" > /dev/null; do sleep 30; done
D=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/$exp
S=$(ls $D | grep -E '^[0-9]+$' | sort -n | tail -1); echo "EVAL_CKPT $D/$S $(date -u +%T)"
[ -d "$D/$S/params" ] || { echo "EVAL_FAIL no ckpt"; exit 1; }
cd /home/USER/v4w/openpi
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
setsid nohup .venv/bin/python /home/USER/v4w/repo/sim/vla/serve_batch.py --config pi05_so101_coord --dir $D/$S \
  --port $port --max-batch 16 --warmup 1,4,8,16 > /home/USER/serve$port.log 2>&1 < /dev/null &
until grep -q SERVE_BATCH_READY /home/USER/serve$port.log; do grep -q Traceback /home/USER/serve$port.log && { echo "EVAL_FAIL serve"; exit 1; }; sleep 10; done
echo "SERVE_OK $(date -u +%T)"
bash /home/USER/v4go.sh v4rec $tag V4_REC=0 V4_POLICY=127.0.0.1:$port V4_POL_K=10 V4_VIDEO=0 WX_N=16 V4_EPISODES=64 SEED=5 V4_SEED=5 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$tag.log 2>/dev/null; do sleep 30; done
echo "EVAL_DONE $(date -u +%T)"
/home/USER/v4w/IsaacLabTutorial/.venv/bin/python /home/USER/evst2.py $tag
