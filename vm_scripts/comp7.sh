#!/bin/bash
# comp7.sh: A token | B prev (rtf1) | C new (rw2) for env 19; B | C for the other envs
FF=/home/USER/v4w/IsaacLabTutorial/.venv/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2
V=/home/USER/v4w/wx/vid; O=$V/out7; mkdir -p $O
FONT=$(fc-list 2>/dev/null | grep -i -m1 -E "dejavusans\.|liberation" | cut -d: -f1)
clip() { ls $V/$1/clips/${1}_env$2_*.mp4 | head -1; }
lab() { echo ",drawtext=fontfile=$FONT:text='$1':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6,drawtext=fontfile=$FONT:text='%{pts\:hms}':x=10:y=40:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6"; }
$FF -y -loglevel error -i $(clip token_on 19) -i $(clip rtf1 19) -i $(clip rw2 19) -filter_complex \
  "[0:v]scale=640:480$(lab 'A one arm at a time (colleague)'),tpad=stop_mode=clone:stop_duration=60[a];[1:v]scale=640:480$(lab 'B previous (retiming)'),tpad=stop_mode=clone:stop_duration=60[b];[2:v]scale=640:480$(lab 'C new (slow-down yield + gate)'),tpad=stop_mode=clone:stop_duration=60[c];[a][b][c]hstack=inputs=3" \
  -t 40 -c:v libx264 -crf 25 -pix_fmt yuv420p $O/rw2abc_env19.mp4
for e in "$@"; do
  $FF -y -loglevel error -i $(clip rtf1 $e) -i $(clip rw2 $e) -filter_complex \
    "[0:v]scale=800:600$(lab 'B previous (retiming)'),tpad=stop_mode=clone:stop_duration=60[b];[1:v]scale=800:600$(lab 'C new (slow-down yield + gate)'),tpad=stop_mode=clone:stop_duration=60[c];[b][c]hstack=inputs=2" \
    -t 48 -c:v libx264 -crf 24 -pix_fmt yuv420p $O/rw2bc_env$e.mp4
done
ls -la $O
