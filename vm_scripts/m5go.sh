#!/bin/bash
# m5go.sh: import p1/p4 5 cm demo parts from attached clones, merge 5 cm demos + 5 cm DAgger (t4d5) into so101_m5d,
# fine-tune from m8d (nvcomp 11/27). 8 cm data left out on purpose (mixed 8/5 cm labels near the other arm = hesitation).
set -e
for h in p1 p4; do M=/mnt/${h}r5; sudo mkdir -p $M; mountpoint -q $M || sudo mount -o ro,noload /dev/disk/by-id/google-${h}rec5-part1 $M
  rm -rf ~/v4w/lerobot_x/so101_coord_${h}m5_*; cp -r $M/home/USER/v4w/lerobot/so101_coord_${h}m5_* ~/v4w/lerobot_x/; sudo umount $M
  echo "$h parts $(ls -d ~/v4w/lerobot_x/so101_coord_${h}m5_* | wc -l)"; done
rm -rf ~/v4w/lerobot/so101_m8d ~/v4w/openpi/checkpoints/pi05_so101_coord/m8d ~/v4w/openpi/checkpoints/pi05_so101_coord/coordq
bash ~/mixmerge.sh so101_m5d "/home/USER/v4w/lerobot:so101_coord_t4d5*" "/home/USER/v4w/lerobot_x:so101_coord_p1m5_*" "/home/USER/v4w/lerobot_x:so101_coord_p4m5_*"
python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_m5d/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])"
df -h ~ | tail -1
export NV_BASE_CK=/home/USER/v4w/keep/m8d/11999 NV_ASSET=so101_cupbasket_v6
bash ~/train.sh m5d NV_REPO=so101_m5d NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
