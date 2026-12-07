#!/bin/bash
# recreal.sh <tag> <n_saved> <seed> [KEY=VAL...]: pure teacher v9 demos (fixed sim, MJ_TRIM_TOL=0.002) with the real
# cell's colours (ep35, 12/6) and the top camera where the real one stands. Raw npz -> $RR/<tag> (default /mnt/s1/vla_real).
# The palette / camera values come from ~/real1206/realcam.env (KEY=VAL lines), so a calibration change is one file.
t=$1; n=$2; sd=$3; shift 3
RR=${RR:-/mnt/s1/vla_real}
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
PAL=$(grep -v '^#' ${REALENV:-/home/USER/real1206/realcam.env} | tr '\n' ' ')
mkdir -p $RR/$t
cd ~; setsid nohup bash ~/v4go.sh v4rec $t V4_REC=1 V4_VIDEO=0 WX_N=${WX_N:-32} V4_EPISODES=100000 WX_VLA_EPISODES=$n \
  WX_VLA_DIR=$RR/$t WX_VLA_SAMPLES=2 SEED=$sd V4_SEED=$sd BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 MJ_TRIM_TOL=0.002 \
  $CO $PAL "$@" < /dev/null > /dev/null 2>&1 &
echo "recreal $t launched"
