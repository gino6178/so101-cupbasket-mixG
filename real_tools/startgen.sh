#!/bin/bash
# startgen.sh <env file>: clean the scratch area and start the real-look generation (run real2) with that env file.
set -e
ls -d ~/v4w/lerobot/so101_coord_real2_* 2>/dev/null | wc -l
rm -rf ~/v4w/lerobot/so101_coord_real2_* /mnt/s1/vla_real; mkdir -p /mnt/s1/vla_real
cp "$1" ~/real1206/realscat.env; tail -5 ~/real1206/realscat.env | tr "\n" " "; echo
rm -f ~/NO_SHUTDOWN; sudo shutdown -c 2>/dev/null || true; df -h / | tail -1
cd ~; setsid nohup bash ~/realgen2.sh 1600 > ~/realgen2.out 2>&1 < /dev/null &
sleep 6; head -2 ~/realgen2.out | cut -c1-100
