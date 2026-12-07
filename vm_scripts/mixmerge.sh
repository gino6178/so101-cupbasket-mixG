#!/bin/bash
# mixmerge.sh <out repo> <dir:glob>...: symlink the selected LeRobot parts as mix_p<k> and merge (copy) into <out repo>
out=$1; shift
M=/home/USER/v4w/lerobot_mix_$out; rm -rf $M; mkdir -p $M; k=0
for spec in "$@"; do d=${spec%%:*}; g=${spec#*:}; for p in $(cd $d && ls -d $g 2>/dev/null); do ln -s $d/$p $M/mix_p$k; k=$((k+1)); done; done
echo "parts $k"
cd /home/USER/v4w/openpi; export HOME=/home/USER/v4w HF_LEROBOT_HOME=/home/USER/v4w/lerobot
rm -rf /home/USER/v4w/lerobot/$out
.venv/bin/python /home/USER/v4w/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out /home/USER/v4w/lerobot/$out 2>&1 | tail -2
