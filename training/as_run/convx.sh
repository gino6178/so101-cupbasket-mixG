#!/bin/bash
# convx.sh <raw root> <recorder dir glob> <host tag> <worker id>: rolling LeRobot conversion (batches of 50, as
# convloop.sh) of ep_*.npz older than 3 min under <raw root>/<glob>/ -> ~/v4w/lerobot/so101_coord_<host>_w<id>_p<k>.
R=$1; GLB=$2; H=$3; W=$4
mkdir -p $R/conv $R/done
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot CUDA_VISIBLE_DEVICES=
cd /home/USER/v4w/openpi
k=0
while true; do
  d=$R/conv/${H}_w${W}_p$k
  (
    flock 9
    files=$(find $R/$GLB -maxdepth 1 -name 'ep_*.npz' -mmin +3 2>/dev/null | sort | head -n 50)
    n=$(echo -n "$files" | grep -c .)
    if [ "$n" -ge 50 ] || { [ -f $R/ALLDONE ] && [ "$n" -gt 0 ]; }; then mkdir -p $d; echo "$files" | xargs -r mv -t $d; fi
  ) 9> $R/conv/.lock
  if [ ! -d $d ]; then
    [ -f $R/ALLDONE ] && [ -z "$(find $R/$GLB -maxdepth 1 -name 'ep_*.npz' 2>/dev/null | head -1)" ] && break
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
