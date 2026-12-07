#!/bin/bash
# zeval.sh: zone (D4RT keep-out velocity tuning) vs oracle baselines, 512 envs, same seed / layouts, staggered starts
L=/home/USER/v4w/IsaacLabTutorial/logs/rsl_rl/bitidy_cup_basket
ck() { ls $L/*_$1/model_*.pt | sort -V | tail -1; }
cd ~
go() {
  t=$1; shift
  OMP_NUM_THREADS=1 setsid nohup timeout ${TMO:-12000} bash ~/v4res_run.sh play $t N=${NE:-512} V4R_WORKERS=20 V4R_LOG=128 MJ_IK_LM=0 SEED=5 \
    CK=$(ck r2_d4cv) V4R_FEAT=d4cv V4R_ZERO=1 "$@" < /dev/null > /dev/null 2>&1 &
  for i in $(seq 120); do sleep 5; grep -a -qE "V4R_PAR|V4RES_EXIT" ~/v4w/wx/v4res_play_$t.log 2>/dev/null && break; done
  sleep 30
  echo "$t $(grep -a -oE "V4R_PAR workers=[0-9]+|V4RES_EXIT=[0-9]+" ~/v4w/wx/v4res_play_$t.log | head -1)"
}
for c in "$@"; do
  case $c in
    z_tok1)    go z_tok1 MJ_TOKEN=1 ;;
    z_tok0)    go z_tok0 MJ_TOKEN=0 ;;
    z_tok0nm)  go z_tok0nm MJ_TOKEN=0 MJ_ROW_MUTEX=0 ;;
    z_zone)    go z_zone MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.5 ;;
    z_zone10)  go z_zone10 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.0 ;;
    z_zone2)   go z_zone2 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.5 ;;
    z_zone2n)  go z_zone2n MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.0 ;;
    z_zone3)   go z_zone3 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.08 ;;
    z_zone3b)  go z_zone3b MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.15 ;;
    z_zonemx)  go z_zonemx MJ_TOKEN=0 MJ_ROW_MUTEX=1 V4R_ZONE=1 V4R_RATE_MAX=1.0 ;;
    z_zone3mx) go z_zone3mx MJ_TOKEN=0 MJ_ROW_MUTEX=1 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.08 ;;
    z_dbg)     go z_dbg MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.0 ;;
    z_zone4)   go z_zone4 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.0 ;;
    z_zone4f)  go z_zone4f MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.08 ;;
    z_zone4mx) go z_zone4mx MJ_TOKEN=0 MJ_ROW_MUTEX=1 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.08 ;;
    s_smoke)   NE=16 go s_smoke MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_SCHED=1 V4R_RATE_MAX=1.5 V4R_LOG=16 ;;
    s_sched)   go s_sched MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_SCHED=1 V4R_RATE_MAX=1.5 ;;
    s_sched10) go s_sched10 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_SCHED=1 V4R_RATE_MAX=1.0 ;;
    s_schedmx) go s_schedmx MJ_TOKEN=0 MJ_ROW_MUTEX=1 V4R_SCHED=1 V4R_RATE_MAX=1.5 ;;
    s2)        go s2 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_SCHED=1 V4R_RATE_MAX=1.5 ;;
    s2_10)     go s2_10 MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_SCHED=1 V4R_RATE_MAX=1.0 ;;
    s2mx)      go s2mx MJ_TOKEN=0 MJ_ROW_MUTEX=1 V4R_SCHED=1 V4R_RATE_MAX=1.5 ;;
    z_zonesp)  go z_zonesp MJ_TOKEN=0 MJ_ROW_MUTEX=0 V4R_ZONE=1 V4R_RATE_MAX=1.33 V4_SPEED=1.5 ;;
    c_smoke)   NE=16 go c_smoke MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 V4R_LOG=16 ;;
    c_coord)   go c_coord MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 ;;
    c_coordz)  go c_coordz MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 V4R_ZONE=1 V4R_RATE_MAX=1.5 V4R_ZONE_FASTM=0.08 ;;
    c_rtf1)    go c_rtf1 MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5 ;;
    c_rtf2)    go c_rtf2 MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_AH=0.35 MJ_RT_ALATH=0.7 MJ_RT_JW=0.25 ;;
    c_c8)      go c_c8 MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1 ;;
    z_rl)      go z_rl MJ_TOKEN=0 V4R_ZERO=0 ;;
    z_tok1sp)  go z_tok1sp MJ_TOKEN=1 V4_SPEED=1.5 ;;
  esac
done
