#!/bin/bash
# nestev2.sh: held-out check of the closed-loop stack release (v8). GPU0/1: nest scenes of seed 23 (64) / 24 (70) with
# MJ_TRIM_TOL=0.002; GPU2: the 96 seed-7 two-arm scenes with it; GPU3: the same 96 without it (same patched run.py, switch off).
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
L7=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
run() { g=$1; t=$2; sd=$3; ls=$4; shift 4
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log /home/USER/v4w/wx/rt_$t
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_VIDEO=0 WX_N=16 V4_EP_LIST=$ls SEED=$sd V4_SEED=$sd BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 MJ_RELTRACE=/home/USER/v4w/wx/rt_$t $CO "$@" < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
run 0 h8_0 23 0,15,26,31,52,100,108,111,115,133,145,218,227,239,243,250,262,281,290,291,310,323,383,401,405,452,500,514,615,626,629,643,653,660,668,730,735,756,770,779,791,796,810,818,827,840,858,868,915,1010,1013,1018,1068,1072,1095,1161,1200,1256,1262,1307,1331,1370,1436,1452 MJ_TRIM_TOL=0.002 & sleep 75
run 1 h8_1 24 1,17,56,93,133,136,164,171,244,270,282,359,400,424,426,447,478,491,492,494,499,507,521,522,526,529,574,591,615,620,628,641,786,805,814,815,831,857,871,897,918,934,944,971,977,1014,1069,1079,1100,1102,1139,1143,1150,1176,1195,1241,1243,1275,1280,1293,1298,1301,1353,1359,1386,1401,1404,1461,1480,1499 MJ_TRIM_TOL=0.002 & sleep 75
run 2 t8_2 7 $L7 MJ_TRIM_TOL=0.002 & sleep 75
run 3 t0_3 7 $L7 &
wait; echo NESTEV2_DONE $(date -u +%T)
