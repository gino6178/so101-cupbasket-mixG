#!/bin/bash
# evtwo.sh: two-arm-only eval on seed 7 (first 96 two-arm layouts from scan2arm.py): GPU0 mixBL, GPU1 mixBL+shield, GPU2 v6, GPU3 v6+shield
until grep -q ALL_EVAL_DONE ~/evcurve.out; do sleep 20; done
pkill -f '[s]erve_batch'; sleep 5
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
BL=/home/USER/v4w/keep/mixBL/11999; V6=/home/USER/v4w/ckpt/53999; CK=($BL $BL $V6 $V6)
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh ${CK[$g]} 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
run() { # gpu tag shield
  CUDA_VISIBLE_DEVICES=$1 bash /home/USER/v4go.sh v4rec $2 V4_REC=0 V4_POLICY=127.0.0.1:811$1 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=$3 WX_N=16 V4_EP_LIST=$LIST SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$2.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $2 $(date -u +%T)"; }
run 0 two_bl 0 & run 1 two_blsh 1 & run 2 two_v6 0 & run 3 two_v6sh 1 &
wait; echo ALL_EVAL_DONE
