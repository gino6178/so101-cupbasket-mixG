#!/bin/bash
# train_dr3.sh <rank> <nnodes> <master_ip> <tag> <iters> [KEY=VAL ...]: residual PPO resume (RESUME, default cbdr2_1100)
# with the cbdr2 setup (cb3b.env + physics DR + frozen normaliser) plus KEY=VAL overrides, e.g. BITIDY_CB_DISTURB_PEN,
# BITIDY_CB_WALL_PEN, BITIDY_CB_OBJ_SEP. Log ~/resmn_<tag>.log
R=$1; NN=$2; M=$3; TAG=$4; IT=$5; shift 5
set -a; . ~/cb3b.env; set +a
unset BITIDY_RETREAT
export BITIDY_CB_PHYS=gains,joints,mass,mat BITIDY_CB_PHYS_LOG=1 BITIDY_FREEZE_NORM=1 BITIDY_GUARD_MAX=50
for kv in "$@"; do export "$kv"; done
export RESUME=${RESUME:-$HOME/cbdr2_1100.pt} PORT=${PORT:-29581} N=${N:-16384}
env | grep -E "^BITIDY_CB_(DISTURB|WALL_PEN|OBJ_SEP|PHYS=|TILT|HTILT|LOW_)" | sort > ~/resmn_$TAG.env
exec bash ~/task_residual_mn.sh $R $NN $M $TAG $HOME/bcx_e1A_r3.pt $TAG $IT
