#!/bin/bash
# dag6.sh (nvcomp 11/28): DAgger round 2 on the best candidate mixBL (+AEGIS qp D=0), SAME 2 cm coordinator teacher as the
# mixB data (MJ_COORD_D default .02, no DART) -> consistent labels; 2/3 recorders two-arm-only layouts, 1/3 all layouts.
# GPU0 first runs the missing seed-6 eval of mixBL+AEGIS (tag blae0_s6), then gets its 3 recorders. tags dg6_i -> t4d6.
CK=/home/USER/v4w/keep/mixBL/11999; R=/home/USER/v4w/wx/vla_dag
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
mkdir -p $R/prev; for d in $R/dg*; do [ -d "$d" ] && mv "$d" $R/prev/; done; rm -f $R/ALLDONE
pkill -f '[s]erve_batch'; sleep 3
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0"
rec() { i=$1; g=$((i % 4)); TW=""; [ $((i % 3)) -ne 2 ] && TW="V4_TWO_ONLY=1"
  CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dg6_$i 100 $((9600 + i)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 $TW $AE; }
t=blae0_s6; rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
CUDA_VISIBLE_DEVICES=0 bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:8110 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 V4_EPISODES=64 SEED=6 V4_SEED=6 BITIDY_CB_RACK=0 $AE < /dev/null > /dev/null 2>&1
for i in 1 2 3 5 6 7 9 10 11; do rec $i; sleep 30; done
for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4d6 $w > ~/convd6_$w.out 2>&1 < /dev/null &); done
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"
for i in 0 4 8; do rec $i; sleep 30; done
echo DAG6_LAUNCHED $(date -u +%T)
