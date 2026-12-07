#!/bin/bash
# pipe2.sh (12/6): after the real-look teacher run (realgen2.sh) -> student-takeover demos in the same sim -> merge with
# the real episodes and the old sim data -> fine-tune from mixH ("mixS") -> evaluations. Log ~/pipe2.out.
# Stage markers ~/p2.<stage>.done let a relaunch resume (raw data on /mnt/s1 is lost on a preemption; parts live on the
# boot disk). Ends with PIPE2_DONE and, unless ~/NO_SHUTDOWN exists, shutdown +25.
W=/home/USER/v4w; R=/home/USER/real1206; PY=$W/openpi/.venv/bin/python; ENVF=$R/tools/realscatD.env
DR=/mnt/s1/vla_dagr; TGT=${TGT:-800}; NAME=mixS
fin() { echo "$1 $(date -u +%T)"; pkill -f '[s]erve_batch'; [ -f /home/USER/NO_SHUTDOWN ] || sudo shutdown -h +25; exit 0; }
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 8; }
servers() {  # servers <ckpt dir>: one batched pi0.5 server per GPU on 8110..8113
  export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999
  pkill -f '[s]erve_batch'; sleep 3
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $1 811$g 0.35 > /dev/null; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && return 1; sleep 10; done; done
  echo "SERVERS_READY $(date -u +%T)"; }
echo "START $(date -u +%T)"; mountpoint -q /mnt/s1 || fin NO_SSD
# ---- 0. the teacher run must be finished
until grep -qE "REALGEN_DONE|NO_SSD|NO_ENV" ~/realgen2.out; do sleep 30; done
sudo shutdown -c 2>/dev/null; grep -q REALGEN_DONE ~/realgen2.out || fin TEACHER_RUN_FAILED
rm -f ~/NO_SHUTDOWN  # from here on the VM stops itself when the pipeline ends
echo "TEACHER_PARTS $(ls -d $W/lerobot/so101_coord_real2_* | wc -l) $(date -u +%T)"
# ---- 1. student-takeover demos: mixH drives (K=10, AEGIS qp as in the mixH round), the teacher takes over at U(2,30) s
if [ ! -f ~/p2.dag.done ]; then
  cnt() { find $DR -name 'ep_*.npz' 2>/dev/null | wc -l; }
  mkdir -p $DR/conv $DR/done; rm -f $DR/ALLDONE
  servers $W/keep/mixH/5999 || fin SERVE_FAIL
  n0=$(cnt)
  for i in $(seq 0 11); do g=$((i % 4)); EX=""; [ $((i % 3)) -ne 2 ] && EX="V4_TWO_ONLY=1"
    REALENV=$ENVF RR=$DR CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh dr_${i}_$n0 200 $((9950 + i + n0)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 $EX
    sleep 30; done
  for w in 0 1 2 3; do (setsid nohup bash $R/tools/convx.sh $DR 'dr_*' dagr1 $w > ~/convx_$w.out 2>&1 < /dev/null &); done
  echo "DAG_LAUNCHED $(date -u +%T) have $n0"; T0=$(date +%s)
  while true; do sleep 300; n=$(cnt); echo "$(date -u +%T) takeover demos=$n"
    [ "$n" -ge "$TGT" ] && break; [ $(( $(date +%s) - T0 )) -gt 7200 ] && { echo DAG_TIMEOUT; break; }
    pgrep -f '[w]x_run' > /dev/null || { echo DAG_RECORDERS_GONE; break; }; done
  killsims; pkill -f '[s]erve_batch'; touch $DR/ALLDONE
  sleep 30; until [ "$(pgrep -fc '[c]onvx.sh')" = 0 ]; do sleep 60; done
  echo "DAG_DONE demos=$(cnt) parts=$(ls -d $W/lerobot/so101_coord_dagr1_* 2>/dev/null | wc -l) $(date -u +%T)"; grep -h FAILED ~/convx_*.out
  [ "$(ls -d $W/lerobot/so101_coord_dagr1_* 2>/dev/null | wc -l)" -ge 1 ] && touch ~/p2.dag.done
fi
# ---- 2. real episodes (ep35 + ep44-58; ep52 and ep58 held out) -> model convention -> one LeRobot part
mkdir -p /mnt/s1/parts /mnt/s1/lerobot /mnt/s1/ck /mnt/s1/tmp
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot
rm -rf $R/conv_new /mnt/s1/parts/real8
$PY $R/tools/real2sim.py $R/xnew $R/conv_new 00035 00044 00045 00047 00048 00050 00054 00057 | tail -2
$PY $W/repo/sim/vla/convert_to_lerobot.py --src $R/conv_new --repo so101_real8 --root /mnt/s1/parts/real8 2>&1 | tail -1
[ -f /mnt/s1/parts/real8/meta/info.json ] || fin PART_FAIL
# ---- 3. mix: old sim (mixH's 121 parts) x1, new teacher parts x2, takeover parts x2, real x65
M=/mnt/s1/mix_$NAME; rm -rf $M; mkdir -p $M; k=0
add() { ln -s $(readlink -f $1) $M/mix_p$k; k=$((k+1)); }
for p in $(ls -d $W/lerobot_mix_so101_mixH/mix_p*); do add $p; done; echo "old sim parts $k"
for rep in 1 2; do for p in $(ls -d $W/lerobot/so101_coord_real2_* $W/lerobot/so101_coord_dagr1_* 2>/dev/null); do add $p; done; done; echo "+ new sim (x2) -> $k"
for i in $(seq 1 65); do add /mnt/s1/parts/real8; done; echo "+ real (x65) -> $k"
rm -rf /mnt/s1/lerobot/so101_$NAME
$PY $W/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out /mnt/s1/lerobot/so101_$NAME 2>&1 | tail -2
python3 -c "import json;i=json.load(open('/mnt/s1/lerobot/so101_$NAME/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || fin MERGE_FAIL
for n_ in real2 dagr1; do python3 -c "
import json,glob
e=f=0
for p in glob.glob('$W/lerobot/so101_coord_${n_}_*/meta/info.json'):
    i=json.load(open(p)); e+=i['total_episodes']; f+=i['total_frames']
print('PART_SET ${n_} episodes',e,'frames',f)"; done
python3 -c "import json;i=json.load(open('/mnt/s1/parts/real8/meta/info.json'));print('PART_SET real8 episodes',i['total_episodes'],'frames',i['total_frames'])"
# ---- 4. fine-tune from mixH, mixH's recipe
if [ ! -f ~/p2.train.done ]; then
  echo "TRAIN_START $(date -u +%T)"
  export NV_BASE_CK=$W/keep/mixH/5999 NV_ASSET=so101_cupbasket_v6 WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_$NAME NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
  .venv/bin/python scripts/train.py pi05_so101_coord --exp-name=$NAME --overwrite --checkpoint-base-dir=/mnt/s1/ck > /home/USER/train_$NAME.log 2>&1 < /dev/null
  C=/mnt/s1/ck/pi05_so101_coord/$NAME/5999; [ -d $C/params ] || fin NO_CKPT
  rm -rf $W/keep/sfA  # room on the boot disk (sfA = the negative Spatial Forcing run, results kept in the report folder)
  mkdir -p $W/keep/$NAME/5999 && cp -r $C/params $C/assets $W/keep/$NAME/5999/ || fin COPY_FAIL
  touch ~/p2.train.done; echo "TRAIN_DONE $(date -u +%T)"
fi
# ---- 5. evaluations: (a) open-loop replay on the real frames, (b) closed loop in the real-look sim (new model, then mixH
#         as the reference on the same seeds), (c) the standard 320 old-look episodes
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 CUDA_VISIBLE_DEVICES=0 NV_BASE_CK=$W/ckpt/53999 NV_ASSET=so101_cupbasket_v6
.venv/bin/python $R/tools/replay3.py $R/xnew $W/keep/$NAME/5999 $R/replay3_$NAME.npz > $R/replay3_$NAME.log 2>&1; tail -1 $R/replay3_$NAME.log
.venv/bin/python $R/tools/replay3.py $R/xnew $W/keep/mixH/5999 $R/replay3_mixH_new.npz > $R/replay3_mixH_new.log 2>&1; tail -1 $R/replay3_mixH_new.log
unset CUDA_VISIBLE_DEVICES XLA_PYTHON_CLIENT_MEM_FRACTION; export HOME=/home/USER; cd /home/USER
evnew() {  # evnew <ckpt dir> <tag>: 4 x 16 envs x 60 episodes, no AEGIS, K=10
  servers $1 || { echo "EVNEW_SERVE_FAIL $2"; return; }
  for g in 0 1 2 3; do rm -rf $W/wx/v4rec_${2}_$g $W/wx/v4rec_${2}_$g.log
    REALENV=$ENVF RR=/mnt/s1/vla_ev CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh ${2}_$g 100000 $((7100 + g)) V4_REC=0 V4_EPISODES=60 V4_POLICY=127.0.0.1:811$g V4_POL_K=10; sleep 20; done
  T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_${2}_?.log 2>/dev/null | wc -l)" = 4 ]; do sleep 30; [ $(( $(date +%s) - T0 )) -gt 3000 ] && { echo "EVNEW_TIMEOUT $2"; break; }; done
  killsims; pkill -f '[s]erve_batch'
  cat $W/wx/v4rec_${2}_?.log | grep -a "V4_EP " > ~/evnew_$2.txt; echo "EVNEW $2 ok $(grep -c 'ok=1' ~/evnew_$2.txt) / $(wc -l < ~/evnew_$2.txt) $(date -u +%T)"; }
evnew $W/keep/$NAME/5999 nS
evnew $W/keep/mixH/5999 nH
CK=$W/keep/$NAME/5999 P=$NAME bash /home/USER/evss_na.sh
cd $W/wx && tar czf /home/USER/${NAME}_eps.tgz v4rec_${NAME}_s*/episodes.jsonl
fin PIPE2_DONE
