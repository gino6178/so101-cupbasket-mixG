#!/bin/bash
# topup.sh <n recorders> <seed0> <n gpus>: more 8 cm + DART demos (tag rec9_i); reuses the running convloops (ALLDONE removed)
N=$1; S0=$2; NG=$3; R=/home/USER/v4w/wx/vla_coord
rm -f $R/ALLDONE
for i in $(seq 0 $((N-1))); do CUDA_VISIBLE_DEVICES=$((i % NG)) bash ~/rec.sh rec9_$i 100 $((S0 + i)) MJ_COORD_D=0.08 V4_DART=0.04; sleep 45; done
echo TOPUP_LAUNCHED
