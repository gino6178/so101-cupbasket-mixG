#!/bin/bash
# comp6.sh <new tag> <envs...>: token (one arm at a time) | chained coord (prev) | new, labelled; + new alone
FF=/home/USER/v4w/IsaacLabTutorial/.venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
V=/home/USER/v4w/wx/vid; O=$V/out6; mkdir -p $O
N=$1; shift
FONT=$(fc-list 2>/dev/null | grep -i -m1 -E "dejavusans\.|liberation" | cut -d: -f1)
clip() { ls $V/$1/clips/${1}_env$2_*.mp4 | head -1; }
lab() { if [ -n "$FONT" ]; then echo ",drawtext=fontfile=$FONT:text='$1':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=fontfile=$FONT:text='%{pts\:hms}':x=10:y=40:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6"; fi; }
for e in "$@"; do
  $FF -y -loglevel error -i $(clip token_on $e) -i $(clip coordc $e) -i $(clip $N $e) -filter_complex \
    "[0:v]scale=640:480$(lab 'A one arm at a time (colleague)'),tpad=stop_mode=clone:stop_duration=60[a];[1:v]scale=640:480$(lab 'B coordinator (previous)'),tpad=stop_mode=clone:stop_duration=60[b];[2:v]scale=640:480$(lab 'C coordinator + retiming (new)'),tpad=stop_mode=clone:stop_duration=60[c];[a][b][c]hstack=inputs=3" \
    -t 46 -c:v libx264 -crf 25 -pix_fmt yuv420p $O/${N}3_env$e.mp4
  $FF -y -loglevel error -i $(clip $N $e) -vf "scale=960:720$(lab 'coordinator + retiming (new)')" -c:v libx264 -crf 22 -pix_fmt yuv420p $O/${N}_env$e.mp4
done
ls -la $O
