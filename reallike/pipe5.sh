#!/bin/bash
# pipe5.sh (12/7): pipe4.sh for the 8-GPU VM (boot disk cloned from t4 while mixS2 was still training there).
#   mount SSD -> patches -> real part -> teacher demos with lag + occupied baskets (starts at once, 16 recorders) ->
#   when the student is there (~/STUDENT_READY holds its checkpoint dir; keep/mixS after the deadline): takeover demos
#   under real-like execution -> real-like evals of the student -> mix -> train "mixT" on 8 GPUs -> evaluations.
# Log ~/pipe5.out. Ends with PIPE5_DONE and shutdown +25 (unless ~/NO_SHUTDOWN5).
W=/home/USER/v4w; R=/home/USER/real1206; PY=$W/openpi/.venv/bin/python; ENVF=$R/tools/realscatD.env
NAME=mixT; STEPS=${STEPS:-12000}; LAST=$((STEPS - 1)); TGT_T=${TGT_T:-1600}; TGT_D=${TGT_D:-800}; TMAX=${TMAX:-10800}
STU_WAIT=${STU_WAIT:-16200}                                    # s from the start until keep/mixS is used as the student
RL="V4_POL_LAT=4,6 V4_LAG=0.12,0.24 V4_LAG_D=0,1"              # real-like execution (student)
PS="MJ_PRESORT_P=0.25"                                          # baskets often occupied at the start
TL="V4_LAG=0.12,0.24 V4_LAG_D=0,1 V4_SPEED=0.6 V4_EP_T=90 $PS"  # teacher under lag: slower, longer limit
LRN=/mnt/s1/lerobot_new; TS=$(date +%s)
fin() { echo "$1 $(date -u +%T)"; touch /home/USER/train5.end; pkill -f '[s]erve_batch'; [ -f /home/USER/NO_SHUTDOWN5 ] || sudo shutdown -h +25; exit 0; }
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 8; }
servers() {  # servers <ckpt dir> <gpus...>: one batched pi0.5 server per listed GPU on port 8110+g
  ck_=$1; shift; export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999
  for g in "$@"; do pkill -f "[s]erve_batch.py.*--port 811$g"; done; sleep 3
  for g in "$@"; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $ck_ 811$g 0.35 > /dev/null; done
  for g in "$@"; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && return 1; sleep 10; done; done
  echo "SERVERS_READY $* $(date -u +%T)"; }
evrun() {  # evrun <tag> <first gpu> [KEY=VAL...]: 4 x 16 envs x 60 episodes on GPUs g0..g0+3 (servers must be up), seeds 7100-7103
  tg=$1; g0=$2; shift 2
  for k in 0 1 2 3; do g=$((g0 + k)); rm -rf $W/wx/v4rec_${tg}_$k $W/wx/v4rec_${tg}_$k.log
    REALENV=$ENVF RR=/mnt/s1/vla_ev CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh ${tg}_$k 100000 $((7100 + k)) V4_REC=0 V4_EPISODES=60 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 "$@"; sleep 20; done; }
evwait() {  # evwait <tag>...: wait for the runs, collect ~/evnew_<tag>.txt
  T0=$(date +%s)
  for tg in "$@"; do until [ "$(grep -al WX_EXIT $W/wx/v4rec_${tg}_?.log 2>/dev/null | wc -l)" = 4 ]; do sleep 30; [ $(( $(date +%s) - T0 )) -gt 4800 ] && { echo "EVNEW_TIMEOUT $tg"; break; }; done; done
  killsims
  for tg in "$@"; do cat $W/wx/v4rec_${tg}_?.log | grep -a "V4_EP " > ~/evnew_$tg.txt; echo "EVNEW $tg ok $(grep -c 'ok=1' ~/evnew_$tg.txt) / $(wc -l < ~/evnew_$tg.txt) $(date -u +%T)"; done; }
cnt() { find $1 -name 'ep_*.npz' 2>/dev/null | wc -l; }
echo "START5 $(date -u +%T) gpus $(nvidia-smi -L | wc -l)"; rm -f /home/USER/train5.end; sudo shutdown -c 2>/dev/null
[ "$(nvidia-smi -L | wc -l)" = 8 ] || fin NOT_8_GPUS
# ---- 0. local SSD
if ! mountpoint -q /mnt/s1; then
  D=$(readlink -f /dev/disk/by-id/google-local-nvme-ssd-0); [ "$(lsblk -dn -o SIZE $D | tr -d ' ')" = 375G ] || fin BAD_DISK
  grep -q "^$D" /proc/mounts && fin DISK_MOUNTED
  [ -z "$(lsblk -n -o FSTYPE $D | tr -d ' \n')" ] || fin DISK_NOT_BLANK
  sudo mkfs.ext4 -q -F $D && sudo mkdir -p /mnt/s1 && sudo mount $D /mnt/s1 && sudo chown USER:USER /mnt/s1 || fin MOUNT_FAIL
fi
rm -rf /home/USER/v4w/keep/mixS2_part
echo "SSD_OK free: $(df -h / | tail -1 | awk '{print $4}') boot, $(df -h /mnt/s1 | tail -1 | awk '{print $4}') ssd"
python3 /home/USER/reallike_patch.py $W/bimanual/oracle_cup_basket_v4.py || fin PATCH_FAIL
python3 /home/USER/presort_patch.py $W/repo/sim/mj/run.py || fin PATCH_FAIL
# ---- 1. real episodes -> model convention -> one LeRobot part
mkdir -p /mnt/s1/parts /mnt/s1/lerobot /mnt/s1/ck /mnt/s1/tmp /mnt/s1/hfcache $LRN
( cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot
  rm -rf /home/USER/real1206/conv_new /mnt/s1/parts/real8
  $PY $R/tools/real2sim.py $R/xnew $R/conv_new 00035 00044 00045 00047 00048 00050 00054 00057 | tail -1
  $PY $W/repo/sim/vla/convert_to_lerobot.py --src $R/conv_new --repo so101_real8 --root /mnt/s1/parts/real8 2>&1 | tail -1 )
[ -f /mnt/s1/parts/real8/meta/info.json ] || fin PART_FAIL
# ---- 2. teacher demos with lag + occupied baskets: 16 recorders x 32 envs, 8 converters
DT=/mnt/s1/vla_real3; DD=/mnt/s1/vla_dagr2; mkdir -p $DT/conv $DT/done $DD/conv $DD/done; rm -f $DT/ALLDONE $DD/ALLDONE
for i in $(seq 0 15); do REALENV=$ENVF RR=$DT CUDA_VISIBLE_DEVICES=$((i % 8)) WX_N=32 bash ~/recreal.sh rt_$i 110 $((9300 + i)) $TL; sleep 40; done
for w in 0 1 2 3 4 5 6 7; do (LR=$LRN setsid nohup bash ~/convy.sh $DT 'rt_*' real3 $w > ~/convy_t$w.out 2>&1 < /dev/null &); done
echo "TEACHER_REC_LAUNCHED $(date -u +%T)"
# ---- 3. the student: mixS2 when it has been brought over (~/STUDENT_READY = its checkpoint dir), else mixS after the deadline
while [ ! -f /home/USER/STUDENT_READY ] && [ $(( $(date +%s) - TS )) -lt $STU_WAIT ]; do sleep 60
  [ $(( ($(date +%s) - TS) % 600 )) -lt 60 ] && echo "$(date -u +%T) waiting for the student, teacher demos=$(cnt $DT)"; done
STU=$(cat /home/USER/STUDENT_READY 2>/dev/null); [ -d "$STU/params" ] || STU=$W/keep/mixS/5999
echo "STUDENT $STU $(date -u +%T) teacher demos=$(cnt $DT)"
# ---- 4. takeover demos under real-like execution (16 recorders x 16 envs)
servers $STU 0 1 2 3 4 5 6 7 || fin SERVE_FAIL
for i in $(seq 0 15); do g=$((i % 8))
  REALENV=$ENVF RR=$DD CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh dq_$i 60 $((9400 + i)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 V4_DG_FAIL=1.5,3 V4_DG_STALL=1.5,3 V4_DG_TMAX=70 V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 $RL V4_SPEED=0.6 V4_EP_T=90 $PS; sleep 30; done
for w in 0 1 2 3 4 5; do (LR=$LRN setsid nohup bash ~/convy.sh $DD 'dq_*' dagr2 $w > ~/convy_d$w.out 2>&1 < /dev/null &); done
echo "TAKEOVER_REC_LAUNCHED $(date -u +%T)"; T0=$(date +%s)
while true; do sleep 300; nt=$(cnt $DT); nd=$(cnt $DD); echo "$(date -u +%T) teacher demos=$nt takeover demos=$nd"
  [ "$nt" -ge "$TGT_T" ] && [ "$nd" -ge "$TGT_D" ] && break; [ $(( $(date +%s) - T0 )) -gt $TMAX ] && { echo REC_TIMEOUT; break; }
  pgrep -f '[w]x_run' > /dev/null || { echo REC_RECORDERS_GONE; break; }; done
killsims; touch $DT/ALLDONE $DD/ALLDONE
# ---- 5. the student under real-like execution while the converters finish: normal scenes (rS) and occupied baskets (pS)
evrun rS 0 $RL; evrun pS 4 $RL $PS; evwait rS pS
pkill -f '[s]erve_batch'
until [ "$(pgrep -fc '[c]onvy.sh')" = 0 ]; do sleep 60; done
nT=$(ls -d $LRN/so101_coord_real3_* 2>/dev/null | wc -l); nD=$(ls -d $LRN/so101_coord_dagr2_* 2>/dev/null | wc -l)
echo "REC_DONE teacher=$(cnt $DT) parts=$nT takeover=$(cnt $DD) parts=$nD $(date -u +%T)"; grep -h FAILED ~/convy_*.out | head -5
[ "$nT" -ge 4 ] || fin NO_NEW_PARTS
rm -rf /mnt/s1/vla_real3/done /mnt/s1/vla_dagr2/done   # raw demos that are converted (room for the merged copy)
# ---- 6. mix: old sim x1, real-look parts without lag x1, lag teacher + lag takeover x3, real x65
M=/mnt/s1/mix_$NAME; rm -rf /mnt/s1/mix_mixT; mkdir -p $M; k=0
add() { ln -s $(readlink -f $1) $M/mix_p$k; k=$((k+1)); }
for p in $(ls -d $W/lerobot_mix_so101_mixH/mix_p*); do add $p; done; echo "old sim parts $k"
for p in $(ls -d $W/lerobot/so101_coord_real2_* $W/lerobot/so101_coord_dagr1_* 2>/dev/null); do add $p; done; echo "+ real-look no lag (x1) -> $k"
for rep in 1 2 3; do for p in $(ls -d $LRN/so101_coord_real3_* $LRN/so101_coord_dagr2_* 2>/dev/null); do add $p; done; done; echo "+ lag teacher / takeover (x3) -> $k"
for i in $(seq 1 65); do add /mnt/s1/parts/real8; done; echo "+ real (x65) -> $k"
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot HF_DATASETS_CACHE=/mnt/s1/hfcache
rm -rf /mnt/s1/lerobot/so101_mixT
$PY $W/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out /mnt/s1/lerobot/so101_$NAME 2>&1 | tail -1
python3 -c "import json;i=json.load(open('/mnt/s1/lerobot/so101_$NAME/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || fin MERGE_FAIL
for n_ in real3 dagr2; do python3 -c "
import json,glob
e=f=0
for p in glob.glob('$LRN/so101_coord_${n_}_*/meta/info.json'):
    i=json.load(open(p)); e+=i['total_episodes']; f+=i['total_frames']
print('PART_SET ${n_} episodes',e,'frames',f)"; done
# ---- 7. train on the 8 GPUs (same recipe: lr 2e-5 cosine, batch 128 split over the GPUs)
echo "TRAIN_START $(date -u +%T) from $STU"
( while [ ! -f /home/USER/train5.end ]; do sleep 120
    for s in 9000 6000 3000; do C=/mnt/s1/ck/pi05_so101_coord/mixT/$s
      if [ -f $C/params/_METADATA ] && [ -d $C/assets ]; then
        if [ ! -f /home/USER/v4w/keep/mixT_part/$s/ok ]; then sleep 90; rm -rf /home/USER/v4w/keep/mixT_part; mkdir -p /home/USER/v4w/keep/mixT_part/$s
          cp -r $C/params $C/assets /home/USER/v4w/keep/mixT_part/$s/ && touch /home/USER/v4w/keep/mixT_part/$s/ok && echo "PART_SAVED $s $(date -u +%T)"; fi
        break; fi; done; done ) &
export NV_BASE_CK=$STU NV_ASSET=so101_cupbasket_v6 WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_$NAME NV_STEPS=$STEPS NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=96
.venv/bin/python scripts/train.py pi05_so101_coord --exp-name=$NAME --overwrite --checkpoint-base-dir=/mnt/s1/ck > /home/USER/train_$NAME.log 2>&1 < /dev/null
touch /home/USER/train5.end; sleep 5
C=/mnt/s1/ck/pi05_so101_coord/$NAME/$LAST; [ -d $C/params ] || fin NO_CKPT
rm -rf /home/USER/v4w/keep/mixT_part
mkdir -p $W/keep/$NAME/$LAST && cp -r $C/params $C/assets $W/keep/$NAME/$LAST/ || fin COPY_FAIL
echo "TRAIN_DONE $(date -u +%T)"
# ---- 8. evaluations: replay on the real frames; real-like sim rT + occupied baskets pT; synchronous nT; old-look 320
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 CUDA_VISIBLE_DEVICES=0 NV_BASE_CK=$W/ckpt/53999 NV_ASSET=so101_cupbasket_v6
.venv/bin/python $R/tools/replay3.py $R/xnew $W/keep/$NAME/$LAST $R/replay3_$NAME.npz > $R/replay3_$NAME.log 2>&1; tail -1 $R/replay3_$NAME.log
unset CUDA_VISIBLE_DEVICES XLA_PYTHON_CLIENT_MEM_FRACTION; export HOME=/home/USER; cd /home/USER
servers $W/keep/$NAME/$LAST 0 1 2 3 4 5 6 7 || echo EVNEW_SERVE_FAIL
evrun rT 0 $RL; evrun pT 4 $RL $PS; evwait rT pT
evrun nT 0; evwait nT
pkill -f '[s]erve_batch'
CK=$W/keep/$NAME/$LAST P=$NAME bash /home/USER/evss_na.sh
cd $W/wx && tar czf /home/USER/${NAME}_eps.tgz v4rec_${NAME}_s*/episodes.jsonl $(ls v4rec_rT_?/episodes.jsonl v4rec_pT_?/episodes.jsonl v4rec_nT_?/episodes.jsonl v4rec_rS_?/episodes.jsonl v4rec_pS_?/episodes.jsonl 2>/dev/null)
fin PIPE5_DONE
