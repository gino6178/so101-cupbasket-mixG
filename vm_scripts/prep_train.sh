#!/bin/bash
# prep_train.sh: on this VM, kill recording ghosts, gather finished coordinator LeRobot parts, merge -> so101_coord_v1
pkill -f '[i]saaclab play' ; sleep 3
mkdir -p ~/v4w/lerobot_m; cd ~/v4w/lerobot
for d in $(ls ~/v4w/wx/vla_coord/done); do [ -d so101_coord_$d ] && mv so101_coord_$d ~/v4w/lerobot_m/; done
echo "parts: $(ls ~/v4w/lerobot_m | wc -l)"
cd ~/v4w/openpi; export HOME=/home/USER/v4w HF_LEROBOT_HOME=/home/USER/v4w/lerobot
.venv/bin/python /home/USER/v4w/repo/sim/vla/merge_lerobot.py --root /home/USER/v4w/lerobot_m --parts 'so101_coord_*' --out /home/USER/v4w/lerobot/so101_coord_v1 --move 2>&1 | tail -3
python3 -c "import json; d=json.load(open('/home/USER/v4w/lerobot/so101_coord_v1/meta/info.json')); print('MERGED', d['total_episodes'], d['total_frames'])"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
