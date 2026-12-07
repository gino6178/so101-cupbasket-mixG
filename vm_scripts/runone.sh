#!/bin/bash
# runone.sh <gpu> <tag> <s7|s5> [KEY=VAL...]: one eval on an already running server 811<gpu>
g=$1; t=$2; ss=$3; shift 3
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
if [ "$ss" = s7 ]; then SE="V4_EP_LIST=$LIST SEED=7 V4_SEED=7"; else SE="V4_EPISODES=64 SEED=5 V4_SEED=5"; fi
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 $SE BITIDY_CB_RACK=0 "$@" < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"
