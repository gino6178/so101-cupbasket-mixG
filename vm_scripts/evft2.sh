#!/bin/bash
# evft2.sh <exp> <tag> <port>: wait for training <exp>, serve last ckpt (env NV_ASSET / NV_BASE_CK as trained), eval the
# 64-scene basket set without and with the policy shield (<tag>, <tag>sh)
exp=$1; tag=$2; port=$3
while pgrep -f "[s]cripts/train.py pi05_so101_coord --exp-name=$exp" > /dev/null; do sleep 30; done
D=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/$exp; S=$(ls $D | grep -E '^[0-9]+$' | sort -n | tail -1)
echo "EVAL_CKPT $D/$S $(date -u +%T)"; [ -d "$D/$S/params" ] && [ "$S" -ge $(( ${NV_STEPS:-3000} - 1 )) ] || { echo "EVAL_FAIL partial=$S"; exit 1; }
CFG=pi05_so101_coord bash ~/serve.sh $D/$S $port 0.3
until grep -q SERVE_BATCH_READY ~/serve$port.log; do grep -q Traceback ~/serve$port.log && { echo SERVE_FAIL; exit 1; }; sleep 10; done
grep "norm stats" ~/serve$port.log | tail -1
for t in $tag ${tag}sh; do
  sh=0; [ $t != $tag ] && sh=1
  bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:$port V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=$sh WX_N=16 V4_EPISODES=64 SEED=5 V4_SEED=5 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done
  echo "EVAL_DONE $t $(date -u +%T)"
done
