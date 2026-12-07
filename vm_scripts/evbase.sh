#!/bin/bash
# evbase.sh <ckpt dir> <asset id> <tag> <port>: serve a colleague checkpoint with our pi05_so101_coord config, 64-scene basket eval
ck=$1; aid=$2; tag=$3; port=$4
until grep -q 'EVAL_DONE\|EVAL_FAIL' ~/eval_ft1.out 2>/dev/null; do sleep 30; done
pkill -f "[s]erve_batch.py.*--port 8102"; sleep 5
CFG=pi05_so101_coord NV_BASE_CK=$ck NV_ASSET=$aid bash ~/serve.sh $ck $port 0.3
until grep -q SERVE_BATCH_READY ~/serve$port.log; do grep -q Traceback ~/serve$port.log && { echo SERVE_FAIL; tail -5 ~/serve$port.log; exit 1; }; sleep 10; done
grep "norm stats" ~/serve$port.log
bash /home/USER/v4go.sh v4rec $tag V4_REC=0 V4_POLICY=127.0.0.1:$port V4_POL_K=10 V4_VIDEO=0 WX_N=16 V4_EPISODES=64 SEED=5 V4_SEED=5 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$tag.log 2>/dev/null; do sleep 30; done
echo "BASE_DONE $tag"
