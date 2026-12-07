#!/bin/bash
# evaeg.sh "<gpu>:<tag>:<seedset>:<extra env...>" ... : mixBL + AEGIS evals, one server + one sim per GPU (nvcomp 11/27)
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
BL=/home/USER/v4w/keep/mixBL/11999
for spec in "$@"; do g=${spec%%:*}; rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $BL 811$g 0.35; done
for spec in "$@"; do g=${spec%%:*}; until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
run() { # gpu tag seedset extra...
  g=$1; t=$2; ss=$3; shift 3
  if [ "$ss" = s7 ]; then SE="V4_EP_LIST=$LIST SEED=7 V4_SEED=7"; else SE="V4_EPISODES=64 SEED=5 V4_SEED=5"; fi
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 $SE BITIDY_CB_RACK=0 "$@" < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"; }
for spec in "$@"; do IFS=: read -r g t ss ex <<< "$spec"; run $g $t $ss $ex & done
wait; echo ALL_EVAL_DONE $(date -u +%T)
