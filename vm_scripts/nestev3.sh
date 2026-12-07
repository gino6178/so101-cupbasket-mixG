#!/bin/bash
# nestev3.sh: v9 (closed loop for cups only). GPU0/1: the 96 seed-7 two-arm scenes (48 each); GPU2/3: repeat of the seed-22 nest scenes.
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
L7=($(python3 -c "import json;t=json.load(open('/home/USER/two7.json'))['two'][:96];print(' '.join(','.join(map(str,t[i::2])) for i in range(2)))"))
run() { g=$1; t=$2; sd=$3; ls=$4; shift 4
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log /home/USER/v4w/wx/rt_$t
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_VIDEO=0 WX_N=16 V4_EP_LIST=$ls SEED=$sd V4_SEED=$sd BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 MJ_RELTRACE=/home/USER/v4w/wx/rt_$t $CO MJ_TRIM_TOL=0.002 < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
run 0 t9_0 7 ${L7[0]} & sleep 75
run 1 t9_1 7 ${L7[1]} & sleep 75
run 2 r9_2 22 27,56,120,190,267,355,387,476,553,631,667,741,760,906,944,957,1041,1157,1194,1287,1310,1325,1435,1480 & sleep 75
run 3 r9_3 22 40,100,173,218,277,360,442,524,613,658,677,745,813,911,945,1000,1063,1172,1253,1306,1311,1382,1451,1491 &
wait; echo NESTEV3_DONE $(date -u +%T)
