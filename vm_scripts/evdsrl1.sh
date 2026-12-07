#!/bin/bash
# evdsrl1.sh P=<tag> LOAD=<ckpt> [G=3]: same 320-ep eval as evdsrl.sh but everything on ONE GPU (server 811$G, eval proxy
# 831x, 4 sims), without touching a training run on the other GPUs.
P=${P:?}; LOAD=${LOAD:?}; G=${G:-3}; W=/home/USER/v4w; CK=${CK:-$W/keep/mixH/5999}; OUT=/home/USER/dsrl/ev_$P
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999; unset NV_TOP_RES EVX; mkdir -p $OUT; cd ~
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
cp $LOAD $OUT/ckpt_eval.pkl
pkill -f "[s]erve_batch.py.*--port 811$G"; sleep 3; rm -f ~/serve811$G.log
CUDA_VISIBLE_DEVICES=$G CFG=pi05_so101_coord bash ~/serve.sh $CK 811$G 0.35
until grep -q SERVE_BATCH_READY ~/serve811$G.log 2>/dev/null; do sleep 10; done
( cd $W/openpi; export HOME=$W PYTHONPATH=/home/USER/ext/dsrl_site:/home/USER/ext/dsrl_pi0 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$G
  setsid nohup .venv/bin/python /home/USER/dsrl_v4.py --mode eval --load $OUT/ckpt_eval.pkl --sim-ports 8310,8311,8312,8313 --servers 127.0.0.1:811$G,127.0.0.1:811$G,127.0.0.1:811$G,127.0.0.1:811$G --out $OUT ${DARGS:-} > $OUT/proc.out 2>&1 < /dev/null & echo $! > $OUT/pid )
until grep -q DSRL_READY $OUT/proc.out 2>/dev/null; do grep -q Traceback $OUT/proc.out 2>/dev/null && { echo DSRL_FAIL; exit 1; }; sleep 5; done
echo SERVERS_READY $(date -u +%T)
run() { k=$1; t=$2; ss=$3
  case $ss in s7) SE="V4_EP_LIST=$LIST SEED=7 V4_SEED=7";; s5) SE="V4_EPISODES=64 SEED=5 V4_SEED=5";; s6) SE="V4_EPISODES=64 SEED=6 V4_SEED=6";; esac
  rm -rf $W/wx/v4rec_$t $W/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$G bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:831$k V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 $SE BITIDY_CB_RACK=0 V4_AEGIS=0 BITIDY_CB_SUBSTEPS=8 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT $W/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"; }
run 0 ${P}_s7 s7 & sleep 40; run 1 ${P}_s5 s5 & sleep 40; run 2 ${P}_s6 s6 & sleep 40; run 3 ${P}_s7b s7 &
wait; pkill -f "[s]erve_batch.py.*--port 811$G"; kill $(cat $OUT/pid) 2>/dev/null; echo EVDSRL_DONE $(date -u +%T)
