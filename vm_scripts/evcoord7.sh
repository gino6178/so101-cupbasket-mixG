#!/bin/bash
# evcoord7.sh: coordinator teacher (no policy) on the 96 seed-7 two-arm layouts, 3 chunks on GPU1-3
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
L=($(python3 -c "import json;t=json.load(open('/home/USER/two7.json'))['two'][:96];print(' '.join(','.join(map(str,t[i::3])) for i in range(3)))"))
run() { CUDA_VISIBLE_DEVICES=$1 bash /home/USER/v4go.sh v4rec $2 V4_REC=0 V4_VIDEO=0 WX_N=16 V4_EP_LIST=$3 SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 MJ_IK_LM=0 $CO < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$2.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $2 $(date -u +%T)"; }
run 1 coord7a ${L[0]} & sleep 90; run 2 coord7b ${L[1]} & sleep 90; run 3 coord7c ${L[2]} &
wait; echo ALL_EVAL_DONE
