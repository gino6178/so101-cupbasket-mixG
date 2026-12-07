#!/bin/bash
# rcrun.sh [N per GPU = 700]: RECAP rollout data. The original (JAX) mixH drives the fixed sim (substeps 8, no AEGIS, natural
# scene mix); EVERY episode is saved (WX_VLA_P_FAIL_SAVE=1; meta ok / failure) with the executed policy command as the action.
# Seeds 9811-9814 (eval uses 5 / 6 / 7 / 31). One server + one 16-env sim per GPU, 8 rolling converters (convrc.sh).
N=${1:-700}; W=/home/USER/v4w; CK=$W/keep/mixH/5999; R=$W/wx/vla_recap
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999; unset NV_TOP_RES EVX
mkdir -p $R; rm -f $R/ALLDONE; cd ~
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
for g in 0 1 2 3; do t=rc$g; mkdir -p $R/$t
  CUDA_VISIBLE_DEVICES=$g setsid nohup bash ~/v4go.sh v4rec rc_$t V4_REC=1 V4_VIDEO=0 WX_N=16 V4_EPISODES=100000 WX_VLA_EPISODES=$N \
    WX_VLA_P_FAIL_SAVE=1 WX_VLA_DIR=$R/$t WX_VLA_TAG=$t WX_VLA_SAMPLES=1 SEED=$((9811 + g)) V4_SEED=$((9811 + g)) \
    BITIDY_CB_RACK=0 BITIDY_CB_SUBSTEPS=8 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_POL_SHIELD=0 < /dev/null > /dev/null 2>&1 &
  sleep 20; done
echo SIMS_LAUNCHED $(date -u +%T)
for w in 0 1 2 3 4 5 6 7; do (setsid nohup bash ~/convrc.sh $w > ~/convrc_$w.out 2>&1 < /dev/null &); done
# when all four sims have ended: tell the converters to finish, stop the servers
while pgrep -f "[w]x_run.sh v4rec rc_rc" > /dev/null; do sleep 60; done
touch $R/ALLDONE; pkill -f '[s]erve_batch.py'; echo RC_SIMS_DONE $(date -u +%T)
