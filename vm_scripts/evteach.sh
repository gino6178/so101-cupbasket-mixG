#!/bin/bash
# evteach.sh P=<tag>: pure teacher (coordinator v9, MJ_TRIM_TOL=0.002) on the SAME 320 fixed-sim eval episodes as the
# policy evals (s7 96 two-arm list, s5 64, s6 64, s7 repeat) -> per-category ceiling of what imitation can reach.
P=${P:-tch}
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
run() { g=$1; t=$2; ss=$3
  case $ss in s7) SE="V4_EP_LIST=$LIST SEED=7 V4_SEED=7";; s5) SE="V4_EPISODES=64 SEED=5 V4_SEED=5";; s6) SE="V4_EPISODES=64 SEED=6 V4_SEED=6";; esac
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_VIDEO=0 WX_N=16 $SE BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 $CO MJ_TRIM_TOL=0.002 ${EXTRA:-} < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
run 0 ${P}_s7 s7 & sleep 75; run 1 ${P}_s5 s5 & sleep 75; run 2 ${P}_s6 s6 & sleep 75; run 3 ${P}_s7b s7 &
wait; echo TEACH_EVAL_DONE $(date -u +%T)
