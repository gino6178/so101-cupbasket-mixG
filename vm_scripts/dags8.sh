#!/bin/bash
# dags8.sh (11/30): DAgger round on the FIXED sim (BITIDY_CB_SUBSTEPS=8): student mixC (+AEGIS qp D0), 2 cm coordinator
# teacher, 12 recorders x <=100 takeover demos (2/3 two-arm-only) -> t4s8; merge mixB + t4d6 + t4s8 -> so101_mixG (mixC's
# recipe with the old-sim round replaced by a fixed-sim round); fine-tune from mixC 6000 steps; eval on the fixed sim (P=g8).
# Stage markers ~/s8.{collect,conv,train,eval}.done let a relaunch after spot preemption resume.
R=/home/USER/v4w/wx/vla_dag; OP=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord; PY=~/v4w/openpi/.venv/bin/python
K=/home/USER/v4w/keep/mixC/5999; SS="BITIDY_CB_SUBSTEPS=8"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
cnt() { find $R/dgs8_* $R/conv/t4s8* $R/done -name 'ep_*.npz' 2>/dev/null | wc -l; }
if [ ! -f ~/s8.collect.done ]; then
  rm -rf $OP/mixF /home/USER/v4w/lerobot/so101_mixF /home/USER/v4w/keep/soupCE $R/prev; df -h / | tail -1
  mkdir -p $R/prev; for d in $R/dg9_*; do [ -d "$d" ] && mv "$d" $R/prev/; done; rm -f $R/ALLDONE
  pkill -f '[s]erve_batch'; sleep 3
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $K 811$g 0.35; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
  echo SERVERS_READY $(date -u +%T)
  AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 $SS"
  n0=$(cnt); left=$(( (1050 - n0) / 12 + 1 )); [ $left -gt 100 ] && left=100
  rec() { i=$1; g=$((i % 4)); TW=""; [ $((i % 3)) -ne 2 ] && TW="V4_TWO_ONLY=1"
    CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dgs8_${i}_$n0 $left $((8800 + i + n0)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 $TW $AE; }
  for i in $(seq 0 11); do rec $i; sleep 30; done
  for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s8 $w > ~/convs8_$w.out 2>&1 < /dev/null &); done
  echo COLLECT_LAUNCHED $(date -u +%T) have $n0
  T0=$(date +%s)
  while true; do sleep 600; n=$(cnt); echo "$(date -u +%T) saves=$n"
    [ "$n" -ge 1050 ] && break; [ $(( $(date +%s) - T0 )) -gt 9000 ] && break
    pgrep -f '[v]4go.sh v4rec dgs8_' > /dev/null || pgrep -f '[w]x_run' > /dev/null || break; done
  bash ~/stop6.sh; echo "COLLECT_DONE $(cnt)"; touch ~/s8.collect.done
fi
if [ ! -f ~/s8.conv.done ]; then
  pgrep -fc '[c]onvdag' > /dev/null || for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s8 $w > ~/convs8_$w.out 2>&1 < /dev/null &); done
  sleep 30; until [ "$(pgrep -fc '[c]onvdag')" = 0 ]; do sleep 60; done; echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convs8_*.out
  rm -rf $R/done
  bash ~/mixmerge.sh so101_mixG "/home/USER/v4w/lerobot_mix_so101_mixB:mix_p*" "/home/USER/v4w/lerobot:so101_coord_t4d6_*" "/home/USER/v4w/lerobot:so101_coord_t4s8_*" || { echo MERGE_FAIL; exit 1; }
  python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_mixG/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || exit 1
  touch ~/s8.conv.done; df -h / | tail -1
fi
if [ ! -f ~/s8.train.done ]; then
  export NV_BASE_CK=$K NV_ASSET=so101_cupbasket_v6
  if [ -d $OP/mixG ]; then ( cd /home/USER/v4w/openpi; export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_mixG NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
      rm -rf $OP/mixG/*.orbax-checkpoint-tmp-*; mv /home/USER/train_mixG.log /home/USER/train_mixG_prev.log
      setsid nohup .venv/bin/python scripts/train.py pi05_so101_coord --exp-name=mixG --resume > /home/USER/train_mixG.log 2>&1 < /dev/null & ); echo TRAIN_RESUMED
  else bash ~/train.sh mixG NV_REPO=so101_mixG NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64; fi
  sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
  grep -a Traceback ~/train_mixG.log && { echo TRAIN_FAIL; exit 1; }
  C=$OP/mixG/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
  mkdir -p /home/USER/v4w/keep/mixG/5999 && cp -r $C/params $C/assets /home/USER/v4w/keep/mixG/5999/ && touch ~/s8.train.done
  echo "TRAIN_DONE $(date -u +%T)"
fi
export HOME=/home/USER; cd ~
if [ ! -f ~/s8.eval.done ]; then CK=/home/USER/v4w/keep/mixG/5999 P=g8 bash ~/evss_ae.sh && touch ~/s8.eval.done; fi
pkill -f '[s]erve_batch'
$PY evsplit.py v6=v8_s5+v8_s6 mixC=m8_s5+m8_s6 mixG=g8_s5+g8_s6
$PY evsplit.py v6_s7=v8_s7+v8_s7b mixC_s7=m8_s7+m8_s7b mixG_s7=g8_s7+g8_s7b
python3 -c "
import json
for p in ('v8','m8','g8'):
    E=[json.loads(l) for t in ('s5','s6','s7','s7b') for l in open(f'/home/USER/v4w/wx/v4rec_{p}_{t}/episodes.jsonl')]
    print(p,'n',len(E),'succ',round(sum(e['ok'] for e in E)/len(E),3),'eject_eps',sum(e.get('ej',[0])[0]>0 for e in E))"
python3 failcat2.py g8 | grep -E '^ *[0-9]+ [a-z]|^eps'
echo DAGS8_DONE
