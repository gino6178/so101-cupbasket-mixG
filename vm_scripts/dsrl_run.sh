#!/bin/bash
# dsrl_run.sh <name> [GPUS="0 1 2 3"] [START=5000] [UTD=2] [LOAD=<ckpt>] [EXTRA_SIM="K=V ..."]: DSRL training on t4.
# Frozen pi0.5 mixH servers (811g, with the noise passthrough) + dsrl_v4.py proxy/learner (821g) + one Isaac sim per GPU
# in lockstep RL mode (V4_RL=1), natural scene distribution, no AEGIS, fixed sim (substeps 8), 60 s episodes.
name=${1:?}; GPUS=(${GPUS:-0 1 2 3}); W=/home/USER/v4w; CK=${CK:-$W/keep/mixH/5999}; OUT=/home/USER/dsrl/$name
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999; unset NV_TOP_RES EVX
grep -q nvcomp-dsrl $W/repo/sim/vla/serve_batch.py || { echo NO_NOISE_PATCH_FAIL; exit 1; }
grep -q V4_RL $W/bimanual/oracle_cup_basket_v4.py || { echo NO_RL_PATCH_FAIL; exit 1; }
mkdir -p $OUT; cd ~
[ "${NOKILL:-0}" = 1 ] || { pkill -f '[s]erve_batch'; pkill -f '[d]srl_v4.py'; sleep 4; }
for g in "${GPUS[@]}"; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in "${GPUS[@]}"; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
P=$(printf "821%s," "${GPUS[@]}"); S=$(printf "127.0.0.1:811%s," "${GPUS[@]}")
( cd $W/openpi; export HOME=$W PYTHONPATH=/home/USER/ext/dsrl_site:/home/USER/ext/dsrl_pi0 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${LGPU:-${GPUS[0]}}
  setsid nohup .venv/bin/python /home/USER/dsrl_v4.py --mode ${MODE:-train} --sim-ports ${P%,} --servers ${S%,} --out $OUT --start ${START:-5000} --utd ${UTD:-2} ${LOAD:+--load $LOAD} ${DARGS:-} > $OUT/proc.out 2>&1 < /dev/null & )
until grep -q DSRL_READY $OUT/proc.out 2>/dev/null; do grep -q Traceback $OUT/proc.out 2>/dev/null && { echo DSRL_FAIL; tail -20 $OUT/proc.out; exit 1; }; sleep 5; done
echo DSRL_READY $(date -u +%T)
for g in "${GPUS[@]}"; do t=dsr_${name}_$g
  rm -rf $W/wx/v4rec_$t $W/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$g setsid nohup bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:821$g V4_RL=1 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=${WXN:-16} V4_EPISODES=100000000 SEED=$((9700 + g)) V4_SEED=$((9700 + g)) BITIDY_CB_RACK=0 BITIDY_CB_SUBSTEPS=8 ${EXTRA_SIM:-} < /dev/null > /dev/null 2>&1 &
  sleep 20; done
echo SIMS_LAUNCHED $(date -u +%T)
