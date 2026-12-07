#!/bin/bash
# throughput: V4 oracle, no cameras, N envs, token on/off
for cfg in "64 1" "256 1" "256 0"; do set -- $cfg
  bash ~/v4go.sh v4rec tp_n$1_t$2 V4_REC=0 WX_CAMS=0 WX_REAL=0 WX_N=$1 V4_EPISODES=$1 SEED=3 V4_SEED=3 BITIDY_CB_RACK=0 MJ_TOKEN=$2
done
echo TP_DONE
