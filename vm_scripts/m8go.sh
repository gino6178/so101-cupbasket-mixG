#!/bin/bash
# m8go.sh: import p1 parts from the attached clone, merge all 8 cm + DART parts into so101_m8d, launch training from v6
set -e
M=/mnt/p1; sudo mkdir -p $M; mountpoint -q $M || sudo mount -o ro,noload /dev/disk/by-id/google-p1rec8-part1 $M
cp -r $M/home/USER/v4w/lerobot/so101_coord_p1m8_* ~/v4w/lerobot_x/
sudo umount $M; echo "p1 parts $(ls -d ~/v4w/lerobot_x/so101_coord_p1m8_* | wc -l)"
bash ~/mixmerge.sh so101_m8d "/home/USER/v4w/lerobot:so101_coord_t4m8_*" "/home/USER/v4w/lerobot_x:so101_coord_p4m8_*" "/home/USER/v4w/lerobot_x:so101_coord_p1m8_*"
python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_m8d/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])"
df -h ~ | tail -1
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo
export NV_BASE_CK=/home/USER/v4w/ckpt/53999 NV_ASSET=so101_cupbasket_v6
bash ~/train.sh m8d NV_REPO=so101_m8d NV_STEPS=12000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
