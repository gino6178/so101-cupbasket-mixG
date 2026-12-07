#!/bin/bash
# p4imp.sh: mount the p4 disk clone read-only, copy finished p4m8 LeRobot parts to ~/v4w/lerobot_x, raw unconverted demos to vla_coord/rec_p4x
set -e
M=/mnt/p4; sudo mkdir -p $M
mountpoint -q $M || sudo mount -o ro,noload /dev/disk/by-id/google-p4rec8-part1 $M
S=$M/home/USER/v4w; R=/home/USER/v4w/wx/vla_coord
echo "p4 raw total $(find $S/wx/vla_coord -name 'ep_rec8_*.npz' | wc -l)"
mkdir -p ~/v4w/lerobot_x
for d in $(ls $S/wx/vla_coord/done | grep '^p4m8_'); do cp -r $S/lerobot/so101_coord_$d ~/v4w/lerobot_x/; echo "part $d $(ls $S/wx/vla_coord/done/$d | wc -l)"; done
mkdir -p $R/rec_p4x
find $S/wx/vla_coord/rec8_* $S/wx/vla_coord/conv -name 'ep_rec8_*.npz' | grep -v '/done/' > /tmp/p4raw.lst || true
echo "raw to convert $(wc -l < /tmp/p4raw.lst)"
xargs -a /tmp/p4raw.lst -r cp -p -t $R/rec_p4x/
ls $R/rec_p4x | wc -l
echo P4IMP_DONE
