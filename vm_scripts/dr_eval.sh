#!/bin/bash
# dr_eval.sh <model.pt> <tag> <off|on|part[,part]> [N=1024] [SEED]: teacher eval on the new geometry (cb3_geo.env, no
# BITIDY_RETREAT, no tilt pen) with BITIDY_CB_DIAG=1. on = BITIDY_CB_PHYS=gains,joints,mass,mat. Log ~/reseval_<tag>.log
M=$1; TAG=$2; P=$3; N=${4:-1024}; export SEED=${5:-5}
KV=$(grep -v '^#' ~/cb3_geo.env | tr '\n' ' ')
case "$P" in off) PH="";; on) PH=BITIDY_CB_PHYS=gains,joints,mass,mat;; *) PH=BITIDY_CB_PHYS=$P;; esac
unset BITIDY_RETREAT BITIDY_CB_TILT_PEN BITIDY_CB_PHYS
bash ~/res_eval2.sh $M $TAG $N 0 BITIDY_CB_DIAG=1 BITIDY_CB_PHYS_LOG=1 $KV $PH
