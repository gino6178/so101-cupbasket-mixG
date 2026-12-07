#!/bin/bash
# mixr.sh: real co-training round "mixR" (12/6): 6 real IK episodes (converted, x100) + mixH sim data, from mixH, mixH recipe.
W=/home/USER/v4w; R=/home/USER/real1206; PY=$W/openpi/.venv/bin/python
fin() { echo "$1 $(date -u +%T)"; [ -f /home/USER/NO_SHUTDOWN ] || sudo shutdown -h +20; exit 0; }
echo "START $(date -u +%T)"
if ! mountpoint -q /mnt/s1; then
  D=${SSD:?}; [ "$(lsblk -dn -o SIZE $D | tr -d ' ')" = 375G ] || fin BAD_DISK
  grep -q "^$D" /proc/mounts && fin DISK_MOUNTED
  sudo mkfs.ext4 -q -F $D && sudo mkdir -p /mnt/s1 && sudo mount $D /mnt/s1 && sudo chown USER:USER /mnt/s1 || fin MOUNT_FAIL
fi
mkdir -p /mnt/s1/parts /mnt/s1/lerobot /mnt/s1/ck /mnt/s1/tmp
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot
$PY $R/tools/real2sim.py $R/x $R/conv_train 00024 00025 00026 00027 00029 00031 | tail -3
rm -rf /mnt/s1/parts/real6
$PY $W/repo/sim/vla/convert_to_lerobot.py --src $R/conv_train --repo so101_real6 --root /mnt/s1/parts/real6 2>&1 | tail -1
[ -f /mnt/s1/parts/real6/meta/info.json ] || fin PART_FAIL
M=/mnt/s1/mix_mixR; rm -rf $M; mkdir -p $M; k=0
for p in $(ls -d $W/lerobot_mix_so101_mixH/mix_p*); do ln -s $(readlink -f $p) $M/mix_p$k; k=$((k+1)); done
echo "sim parts $k"
for i in $(seq 1 100); do ln -s /mnt/s1/parts/real6 $M/mix_p$k; k=$((k+1)); done
rm -rf /mnt/s1/lerobot/so101_mixR
$PY $W/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out /mnt/s1/lerobot/so101_mixR 2>&1 | tail -2
python3 -c "import json;i=json.load(open('/mnt/s1/lerobot/so101_mixR/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || fin MERGE_FAIL
echo "TRAIN_START $(date -u +%T)"
export NV_BASE_CK=$W/keep/mixH/5999 NV_ASSET=so101_cupbasket_v6 WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_mixR NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
.venv/bin/python scripts/train.py pi05_so101_coord --exp-name=mixR --overwrite --checkpoint-base-dir=/mnt/s1/ck > /home/USER/train_mixR.log 2>&1 < /dev/null
C=/mnt/s1/ck/pi05_so101_coord/mixR/5999; [ -d $C/params ] || fin NO_CKPT
mkdir -p $W/keep/mixR/5999 && cp -r $C/params $C/assets $W/keep/mixR/5999/ || fin COPY_FAIL
echo "TRAIN_DONE $(date -u +%T)"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 CUDA_VISIBLE_DEVICES=0 NV_BASE_CK=$W/ckpt/53999
.venv/bin/python $R/tools/replay3.py $R/x $W/keep/mixR/5999 $R/replay3_mixR.npz > $R/replay3.log 2>&1; tail -1 $R/replay3.log
unset CUDA_VISIBLE_DEVICES XLA_PYTHON_CLIENT_MEM_FRACTION
export HOME=/home/USER; cd /home/USER
CK=$W/keep/mixR/5999 P=mixR bash /home/USER/evss_na.sh
cd $W/wx && tar czf /home/USER/mixR_eps.tgz v4rec_mixR_s*/episodes.jsonl
fin ALL_DONE
