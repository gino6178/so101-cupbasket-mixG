#!/bin/bash
# evcat_t.sh P=<tag> [CATS="bb cc cb o2"] [EXTRA="K=V ..."]: pure teacher v9 on the seed-31 per-category scene lists
# (cat31.json: bb bowl+bowl 84, cc cup+cup 76, cb cup+bowl 96, o2 two tasks one arm 64, ta two-arm diff 64, s1 single 32),
# one category per GPU, release tracer on. Fixed sim (substeps 8).
P=${P:-tc}; CATS=(${CATS:-bb cc cb o2})
CO="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 MJ_WARP=1 MJ_RESPECT=2 V4_GATE_SETTLE=0.25"
run() { g=$1; c=$2; t=${P}_$c; ls=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/cat31.json'))['$c'][:${NSC:-9999}])))")
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log /home/USER/v4w/wx/rt_$t
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_VIDEO=0 WX_N=${WXN:-16} V4_EP_LIST=$ls SEED=31 V4_SEED=31 BITIDY_CB_RACK=0 MJ_IK_LM=0 BITIDY_CB_SUBSTEPS=8 MJ_RELTRACE=/home/USER/v4w/wx/rt_$t $CO MJ_TRIM_TOL=0.002 ${EXTRA:-} < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
g=${G0:-0}; for c in "${CATS[@]}"; do run $((g % 4)) $c & sleep 75; g=$((g + 1)); done
wait; echo CAT_EVAL_DONE $(date -u +%T)
