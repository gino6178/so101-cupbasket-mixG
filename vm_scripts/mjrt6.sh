#!/bin/bash
# mjrt6.sh <seed> <workers>
export WK=$2 SEED=$1
C="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend"
bash ~/mjc.sh t20s$1 128 $C MJ_RT_TILT=20
bash ~/mjc.sh t30s$1 128 $C MJ_RT_TILT=30
bash ~/mjc.sh t0s$1 128 $C
