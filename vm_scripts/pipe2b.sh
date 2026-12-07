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
echo "RESTART $(date -u +%T) (stages 4-5 only)"; mountpoint -q /mnt/s1 || fin NO_SSD
echo "restart cause: boot disk full while building the dataset cache"
echo "restart fix: HF_DATASETS_CACHE on /mnt/s1, old caches removed, keep/sfA moved to /mnt/s1"
echo "restart free: $(df -h / | tail -1 | awk '{print $4}') boot, $(df -h /mnt/s1 | tail -1 | awk '{print $4}') ssd"
sudo shutdown -c 2>/dev/null; rm -f /home/USER/NO_SHUTDOWN
mkdir -p /mnt/s1/ck /mnt/s1/tmp /mnt/s1/hfcache
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot HF_DATASETS_CACHE=/mnt/s1/hfcache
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
