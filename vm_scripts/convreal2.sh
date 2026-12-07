#!/bin/bash
# convreal.sh <host tag> <worker id>: rolling LeRobot conversion of finished real-look teacher demos
# (/mnt/s1/vla_real/rs_*/ep_*.npz older than 3 min) in batches of 50 -> repo so101_coord_<host>_w<id>_p<k> on the boot
# disk; raw moved to /mnt/s1/vla_real/done after. Same logic as convloop.sh.
H=$1; W=$2
R=/mnt/s1/vla_real; mkdir -p $R/conv $R/done
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot CUDA_VISIBLE_DEVICES=
cd /home/USER/v4w/openpi
k=0
while true; do
  d=$R/conv/${H}_w${W}_p$k
  (
    flock 9
    files=$(find $R/rs_* -maxdepth 1 -name 'ep_*.npz' -mmin +3 2>/dev/null | sort | head -n 50)
    n=$(echo -n "$files" | grep -c .)
    if [ "$n" -ge 50 ] || { [ -f $R/ALLDONE ] && [ "$n" -gt 0 ]; }; then mkdir -p $d; echo "$files" | xargs -r mv -t $d; fi
  ) 9> $R/conv/.lock
  if [ ! -d $d ]; then
    [ -f $R/ALLDONE ] && [ -z "$(find $R/rs_* -maxdepth 1 -name 'ep_*.npz' 2>/dev/null | head -1)" ] && break
    sleep 60; continue
  fi
  echo "[$(date -u +%T)] part $k: $(ls $d | wc -l)"
  if nice -n 5 .venv/bin/python /home/USER/v4w/repo/sim/vla/convert_to_lerobot.py --src $d --repo so101_coord_${H}_w${W}_p$k > $R/conv/log_${H}_w${W}_p$k.txt 2>&1; then
    mv $d $R/done/; echo "  ok $(grep -a LEROBOT_DONE $R/conv/log_${H}_w${W}_p$k.txt)"
  else
    echo "  FAILED part $k"; mv $d $R/conv/failed_${H}_w${W}_p$k
  fi
  k=$((k + 1))
done
echo CONV_EXIT
