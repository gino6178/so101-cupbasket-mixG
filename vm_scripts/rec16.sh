#!/bin/bash
# rec16.sh <host tag> <seed0>: 16 recorders on 4 GPUs (8 cm teacher + DART 0.04 rad, 100 saved demos each) + 4 converters
H=$1; S0=$2; R=/home/USER/v4w/wx/vla_coord
mkdir -p $R/old; for d in $R/rec*; do [ -d "$d" ] && mv "$d" $R/old/; done; rm -f $R/ALLDONE
for i in $(seq 0 15); do CUDA_VISIBLE_DEVICES=$((i % 4)) bash ~/rec.sh rec8_$i 100 $((S0 + i)) MJ_COORD_D=0.08 V4_DART=0.04; sleep 45; done
for w in 0 1 2 3; do (setsid nohup bash ~/convloop.sh $H $w > ~/conv8_$w.out 2>&1 < /dev/null &); done
echo REC16_LAUNCHED
