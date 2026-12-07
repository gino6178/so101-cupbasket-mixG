#!/bin/bash
# convrc.sh <worker id>: rolling LeRobot conversion of mixH rollout episodes (successes AND failures, ep_*.npz older than
# 3 min under ~/v4w/wx/vla_recap/rc*/) in batches of 40 -> repo ~/v4w/lerobot_rc/so101_rc_w<id>_p<k> (v2.1 video, with
# is_success). The raw npz of a converted batch are deleted (disk). Stops when $R/ALLDONE exists and nothing is left.
W=$1
R=/home/USER/v4w/wx/vla_recap; mkdir -p $R/conv /home/USER/v4w/lerobot_rc
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot_rc CUDA_VISIBLE_DEVICES=
cd /home/USER/v4w/openpi
conv() { nice -n 5 .venv/bin/python /home/USER/convert_to_lerobot_rc.py --ok-only 0 --src $1 --repo so101_rc_w${W}_p$2 > $R/conv/log_w${W}_p$2.txt 2>&1; }
free_k() { k=0; while [ -e $HF_LEROBOT_HOME/so101_rc_w${W}_p$k ] || [ -e $R/conv/failed_w${W}_p$k ]; do k=$((k + 1)); done; }
for d in $(ls -d $R/conv/w${W}_p* 2>/dev/null); do
  n=${d##*_p}; rm -rf $HF_LEROBOT_HOME/so101_rc_w${W}_p$n; echo "[$(date -u +%T)] leftover part $n: $(ls $d | wc -l)"
  if conv $d $n; then rm -rf $d; echo "  ok leftover"; else echo "  FAILED part $n"; mv $d $R/conv/failed_w${W}_p$n; rm -rf $HF_LEROBOT_HOME/so101_rc_w${W}_p$n; fi
done
free_k
while true; do
  d=$R/conv/w${W}_p$k
  (
    flock 9
    files=$(find $R/rc* -maxdepth 1 -name 'ep_*.npz' -mmin +3 2>/dev/null | sort | head -n 40)
    n=$(echo -n "$files" | grep -c .)
    if [ "$n" -ge 40 ] || { [ -f $R/ALLDONE ] && [ "$n" -gt 0 ]; }; then mkdir -p $d; echo "$files" | xargs -r mv -t $d; fi
  ) 9> $R/conv/.lock
  if [ ! -d $d ]; then
    [ -f $R/ALLDONE ] && [ -z "$(find $R/rc* -maxdepth 1 -name 'ep_*.npz' 2>/dev/null | head -1)" ] && break
    sleep 60; continue
  fi
  echo "[$(date -u +%T)] part $k: $(ls $d | wc -l)"
  if conv $d $k; then rm -rf $d; echo "  ok $(grep -a LEROBOT_DONE $R/conv/log_w${W}_p$k.txt | cut -c1-200)"
  else echo "  FAILED part $k"; mv $d $R/conv/failed_w${W}_p$k; rm -rf $HF_LEROBOT_HOME/so101_rc_w${W}_p$k; fi
  free_k
done
echo CONV_EXIT
