#!/bin/bash
# evt4.sh <exp> <steps>: on the 4xH100 VM, after training <exp>, evaluate the final ckpt and v6 in parallel (one server + one sim per GPU)
# GPU0 <exp> seed5 | GPU1 <exp>+shield seed5 | GPU2 <exp> seed6 then <exp>+shield seed6 | GPU3 v6 seed6
exp=$1; steps=$2
while pgrep -f "[s]cripts/train.py pi05_so101_coord --exp-name=$exp" > /dev/null; do sleep 30; done
D=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/$exp; S=$(ls $D | grep -E '^[0-9]+$' | sort -n | tail -1)
echo "EVAL_CKPT $D/$S $(date -u +%T)"; [ -d "$D/$S/params" ] && [ "$S" -ge $((steps-1)) ] || { echo "EVAL_FAIL partial=$S"; exit 1; }
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
for g in 0 1 2 3; do ck=$D/$S; [ $g = 3 ] && ck=/home/USER/v4w/ckpt/53999
  CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $ck 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log; do grep -q Traceback ~/serve811$g.log && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; grep "norm stats" ~/serve811$g.log | tail -1; done
run() { # gpu tag shield seed
  CUDA_VISIBLE_DEVICES=$1 bash /home/USER/v4go.sh v4rec $2 V4_REC=0 V4_POLICY=127.0.0.1:811$1 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=$3 WX_N=16 V4_EPISODES=64 SEED=$4 V4_SEED=$4 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$2.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $2 $(date -u +%T)"; }
T=$3; [ -z "$T" ] && T=b4
run 0 ${T} 0 5 & run 1 ${T}sh 1 5 & (run 2 ${T}s6 0 6; run 2 ${T}shs6 1 6) & run 3 v6s6 0 6 &
wait; echo ALL_EVAL_DONE
