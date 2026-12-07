#!/bin/bash
# evcurve.sh: eval kept mixBL ckpts 3000/6000/9000 (seed5, seed6, no shield) on GPU0-2; v6 seed5 + v6 shield seed5/seed6 on GPU3
pkill -f '[s]erve_policy' ; pkill -f '[s]erve_batch'; sleep 5
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
K=/home/USER/v4w/keep/mixBL; CK=($K/3000 $K/6000 $K/9000 /home/USER/v4w/ckpt/53999)
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh ${CK[$g]} 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; grep "norm stats" ~/serve811$g.log | tail -1; done
run() { # gpu tag shield seed
  CUDA_VISIBLE_DEVICES=$1 bash /home/USER/v4go.sh v4rec $2 V4_REC=0 V4_POLICY=127.0.0.1:811$1 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=$3 WX_N=16 V4_EPISODES=64 SEED=$4 V4_SEED=$4 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$2.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $2 $(date -u +%T)"; }
(run 0 c3k 0 5; run 0 c3ks6 0 6) & (run 1 c6k 0 5; run 1 c6ks6 0 6) & (run 2 c9k 0 5; run 2 c9ks6 0 6) & (run 3 v6t 0 5; run 3 v6tsh 1 5; run 3 v6tshs6 1 6) &
wait; echo ALL_EVAL_DONE
