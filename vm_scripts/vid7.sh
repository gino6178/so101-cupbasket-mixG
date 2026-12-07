#!/bin/bash
# vid3.sh: coordinator teacher clips on the vid2 layouts (N=32 seed 5) + timeline trace
L=/home/USER/v4w/IsaacLabTutorial/logs/rsl_rl/bitidy_cup_basket
ck() { ls $L/*_$1/model_*.pt | sort -V | tail -1; }
cd ~
go() {
  t=$1; shift
  rm -rf ~/v4w/wx/vid/$t
  OMP_NUM_THREADS=1 setsid nohup timeout 3000 bash ~/v4res_run.sh play vid_$t N=32 WX_TOP=1 PRESETS=newton_mjwarp,newton_renderer \
    V4R_VIDEO=1 V4R_VID_ENVS=32 V4R_VID_TAG=$t V4_OUT=/home/USER/v4w/wx/vid/$t V4R_WORKERS=10 MJ_IK_LM=0 SEED=5 \
    CK=$(ck r2_d4cv) V4R_FEAT=d4cv V4R_ZERO=1 "$@" < /dev/null > /dev/null 2>&1 &
  for i in $(seq 120); do sleep 5; grep -a -qE "V4R_VIDEO cam|V4RES_EXIT|Traceback" ~/v4w/wx/v4res_play_vid_$t.log 2>/dev/null && break; done
  echo "$t $(grep -a -oE "V4R_VIDEO cam=[a-z_]+ envs=[0-9]+|V4RES_EXIT=[0-9]+|Traceback" ~/v4w/wx/v4res_play_vid_$t.log | tr "\n" " ")"
}
go rtf1 MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 V4R_TRACE=0,1,5,7,15,19,21,24,25,26,29
