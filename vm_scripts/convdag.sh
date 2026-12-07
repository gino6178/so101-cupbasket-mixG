#!/bin/bash
# convloop.sh <host tag> <worker id>: rolling LeRobot conversion of finished coordinator demos (ep_*.npz older than
# 3 min under ~/v4w/wx/vla_coord/*/) in batches of 50 -> repo so101_coord_<host>_w<id>_p<k>; raw moved to done/ after.
H=$1; W=$2
R=/home/USER/v4w/wx/vla_dag; mkdir -p $R/conv $R/done
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot CUDA_VISIBLE_DEVICES=
cd /home/USER/v4w/openpi
# nvcomp-restart-safe
free_k() { k=0; while [ -e $HF_LEROBOT_HOME/so101_coord_${H}_w${W}_p$k ] || [ -e $R/conv/failed_${H}_w${W}_p$k ] || [ -e $R/done/${H}_w${W}_p$k ]; do k=$((k + 1)); done; }
for d in $(ls -d $R/conv/${H}_w${W}_p* 2>/dev/null); do
  n=${d##*_p}; rm -rf $HF_LEROBOT_HOME/so101_coord_${H}_w${W}_p$n; echo "[$(date -u +%T)] leftover part $n: $(ls $d | wc -l)"
  if nice -n 5 .venv/bin/python /home/USER/v4w/repo/sim/vla/convert_to_lerobot.py ${CONV_EXTRA:-} --src $d --repo so101_coord_${H}_w${W}_p$n > $R/conv/log_${H}_w${W}_p$n.txt 2>&1; then mv $d $R/done/; echo "  ok leftover"; else echo "  FAILED part $n"; mv $d $R/conv/failed_${H}_w${W}_p$n; fi
done
free_k
while true; do
  d=$R/conv/${H}_w${W}_p$k
  (
    flock 9
    files=$(find $R/dg* -maxdepth 1 -name 'ep_*.npz' -mmin +3 2>/dev/null | sort | head -n 50)
    n=$(echo -n "$files" | grep -c .)
    if [ "$n" -ge 50 ] || { [ -f $R/ALLDONE ] && [ "$n" -gt 0 ]; }; then mkdir -p $d; echo "$files" | xargs -r mv -t $d; fi
  ) 9> $R/conv/.lock
  if [ ! -d $d ]; then
    [ -f $R/ALLDONE ] && [ -z "$(find $R/dg* -maxdepth 1 -name 'ep_*.npz' 2>/dev/null | head -1)" ] && break
    sleep 60; continue
  fi
  echo "[$(date -u +%T)] part $k: $(ls $d | wc -l)"
  if nice -n 5 .venv/bin/python /home/USER/v4w/repo/sim/vla/convert_to_lerobot.py ${CONV_EXTRA:-} --src $d --repo so101_coord_${H}_w${W}_p$k > $R/conv/log_${H}_w${W}_p$k.txt 2>&1; then
    mv $d $R/done/; echo "  ok $(grep -a LEROBOT_DONE $R/conv/log_${H}_w${W}_p$k.txt)"
  else
    echo "  FAILED part $k"; mv $d $R/conv/failed_${H}_w${W}_p$k
  fi
  free_k
done
echo CONV_EXIT
