#!/bin/bash
# keepck.sh <exp> <every>: copy params of each finished ckpt step that is a multiple of <every> to ~/v4w/keep/<exp>/<step> (openpi keeps only the last)
exp=$1; ev=$2; D=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/$exp; K=/home/USER/v4w/keep/$exp; mkdir -p $K
while true; do
  for s in $(ls $D 2>/dev/null | grep -E '^[0-9]+$'); do
    if [ $(( (s+1) % ev )) -eq 0 ] || [ $(( s % ev )) -eq 0 ]; then [ -d $K/$s ] || { [ -f $D/$s/params/_METADATA ] || [ -d $D/$s/params ] && sleep 60 && cp -r $D/$s/params $K/$s.tmp && mkdir -p $K/$s && mv $K/$s.tmp $K/$s/params && cp -r $D/$s/assets $K/$s/ && echo "KEPT $s $(date -u +%T)"; }; fi
  done
  pgrep -f "[s]cripts/train.py pi05_so101_coord --exp-name=$exp" > /dev/null || { sleep 120; ls $D | grep -qE '^[0-9]+$' || exit 0; }
  sleep 60
done
