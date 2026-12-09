#!/bin/bash
# pipe7.sh (12/7): the release fix. The real demos' slow release ramp is rewritten to a decisive open (relfast.py), the
# real part is rebuilt (real8f), the mixT mix is re-merged with it ("mixU") WHILE mixT2 keeps training, then mixT2 is
# stopped and "mixU" trains from keep/mixT/11999 (STEPS steps, same recipe, 8 GPUs). Params of every 3000th step ->
# keep/mixU_s<step>. Log ~/pipe7.out. Ends with PIPE7_DONE and shutdown +25 (unless ~/NO_SHUTDOWN7).
W=/home/USER/v4w; R=/home/USER/real1206; PY=$W/openpi/.venv/bin/python
NAME=mixU; BASE=$W/keep/mixT/11999; STEPS=${STEPS:-24000}; LAST=$((STEPS - 1))
fin() { echo "$1 $(date -u +%T)"; touch /home/USER/train7.end; [ -f /home/USER/NO_SHUTDOWN7 ] || sudo shutdown -h +25; exit 0; }
stop() { echo "$1 $(date -u +%T) (mixT2 keeps training)"; exit 0; }
echo "START7 $(date -u +%T)"; rm -f /home/USER/train7.end; touch /home/USER/NO_SHUTDOWN6
[ -d $BASE/params ] || stop NO_BASE
[ -d /mnt/s1/mix_mixT ] || stop NO_MIX
# ---- 1. real part with the decisive release
( cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot
  rm -rf /home/USER/real1206/conv_fast /mnt/s1/parts/real8f
  $PY $R/tools/real2sim.py $R/xnew $R/conv_fast 00035 00044 00045 00047 00048 00050 00054 00057 | tail -1
  $PY $R/tools/relfast.py $R/conv_fast | tail -1
  $PY $W/repo/sim/vla/convert_to_lerobot.py --src $R/conv_fast --repo so101_real8f --root /mnt/s1/parts/real8f 2>&1 | tail -1 )
[ -f /mnt/s1/parts/real8f/meta/info.json ] || stop PART_FAIL
# ---- 2. the mixT mix with real8 replaced by real8f
M=/mnt/s1/mix_$NAME; rm -rf /mnt/s1/mix_mixU; mkdir -p $M; k=0; nr=0
for l in $(ls -d /mnt/s1/mix_mixT/mix_p* | sort -V); do t=$(readlink -f $l)
  [ "$t" = /mnt/s1/parts/real8 ] && { t=/mnt/s1/parts/real8f; nr=$((nr + 1)); }
  ln -s $t $M/mix_p$k; k=$((k + 1)); done
echo "mix parts $k, real copies replaced $nr"; [ "$nr" = 65 ] || stop MIX_FAIL
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot HF_DATASETS_CACHE=/mnt/s1/hfcache
rm -rf /mnt/s1/lerobot/so101_mixU
$PY $W/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out /mnt/s1/lerobot/so101_$NAME 2>&1 | tail -1
python3 -c "import json;i=json.load(open('/mnt/s1/lerobot/so101_$NAME/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || stop MERGE_FAIL
# ---- 3. stop mixT2, free its train state and the old merged copy, train mixU
N_=pipe; pkill -f "bash /home/USER/${N_}6.sh"; pkill -f '[s]cripts/train.py'; touch /home/USER/train6.end; sleep 20
echo "MIXT2_STOPPED $(date -u +%T) at $(grep -a -E 'Step [0-9]+:' /home/USER/train_mixT2.log | tail -1 | cut -c1-40)"
rm -rf /mnt/s1/ck/pi05_so101_coord/mixT2 /mnt/s1/lerobot/so101_mixT
echo "TRAIN_START $(date -u +%T) free: $(df -h / | tail -1 | awk '{print $4}') boot, $(df -h /mnt/s1 | tail -1 | awk '{print $4}') ssd"
( while [ ! -f /home/USER/train7.end ]; do sleep 120
    for C in /mnt/s1/ck/pi05_so101_coord/mixU/[0-9]*; do
      [ -d "$C" ] || continue
      s=$(basename $C); case $s in *[!0-9]*) continue;; esac
      [ $((10#$s % 3000)) = 0 ] && [ "$s" != 0 ] || continue
      if [ -f $C/params/_METADATA ] && [ -d $C/assets ] && [ ! -f /home/USER/v4w/keep/mixU_s$s/ok ]; then sleep 90
        mkdir -p /home/USER/v4w/keep/mixU_s$s && cp -r $C/params $C/assets /home/USER/v4w/keep/mixU_s$s/ && touch /home/USER/v4w/keep/mixU_s$s/ok && echo "PART_SAVED $s $(date -u +%T)"; fi
    done; done ) &
export NV_BASE_CK=$BASE NV_ASSET=so101_cupbasket_v6 WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_$NAME NV_STEPS=$STEPS NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=96
.venv/bin/python scripts/train.py pi05_so101_coord --exp-name=$NAME --overwrite --checkpoint-base-dir=/mnt/s1/ck > /home/USER/train_$NAME.log 2>&1 < /dev/null
touch /home/USER/train7.end; sleep 5
C=/mnt/s1/ck/pi05_so101_coord/$NAME/$LAST; [ -d $C/params ] || fin NO_CKPT
mkdir -p $W/keep/$NAME/$LAST && cp -r $C/params $C/assets $W/keep/$NAME/$LAST/ || fin COPY_FAIL
echo "TRAIN_DONE $(date -u +%T)"
fin PIPE7_DONE
