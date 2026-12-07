#!/bin/bash
# rec.sh <tag> <n_saved> <seed> [KEY=VAL...]: record coordinator demos (V4_REC=1) in the colleague's v4rec harness
t=$1; n=$2; sd=$3; shift 3
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
mkdir -p /home/USER/v4w/wx/vla_coord/$t
cd ~; setsid nohup bash ~/v4go.sh v4rec $t V4_REC=1 V4_VIDEO=0 WX_N=${WX_N:-32} V4_EPISODES=100000 WX_VLA_EPISODES=$n \
  WX_VLA_DIR=/home/USER/v4w/wx/vla_coord/$t WX_VLA_SAMPLES=2 SEED=$sd V4_SEED=$sd BITIDY_CB_RACK=0 MJ_IK_LM=0 $CO "$@" \
  < /dev/null > /dev/null 2>&1 &
echo "rec $t launched"
