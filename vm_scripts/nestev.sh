#!/bin/bash
# nestev.sh <tag> [KEY=VAL...]: coordinator teacher only (no policy) on the two-cups-same-basket scenes of seed 21 (45) and
# seed 22 (48), fixed sim (substeps 8), release trace -> ~/v4w/wx/rt_<tag>_<i>. One sim per GPU.
T=$1; shift
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
S[0]=21; L[0]=9,47,131,158,201,283,350,397,563,649,659,703,865,889,953,1062,1088,1236,1341,1354,1379,1444,1493
S[1]=21; L[1]=43,90,135,165,252,285,357,510,593,655,691,745,869,952,1020,1074,1130,1337,1343,1355,1384,1465
S[2]=22; L[2]=27,56,120,190,267,355,387,476,553,631,667,741,760,906,944,957,1041,1157,1194,1287,1310,1325,1435,1480
S[3]=22; L[3]=40,100,173,218,277,360,442,524,613,658,677,745,813,911,945,1000,1063,1172,1253,1306,1311,1382,1451,1491
run() { g=$1; t=${T}_$g; shift
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log /home/USER/v4w/wx/rt_$t
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_VIDEO=0 WX_N=16 V4_EP_LIST=${L[$g]} SEED=${S[$g]} V4_SEED=${S[$g]} BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 MJ_RELTRACE=/home/USER/v4w/wx/rt_$t $CO "$@" < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
for g in ${GPUS:-0 1 2 3}; do run $g "$@" & sleep 75; done
wait; echo NESTEV_DONE $T $(date -u +%T)
