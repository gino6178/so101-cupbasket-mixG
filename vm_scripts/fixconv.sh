#!/bin/bash
# fixconv.sh: after the 12/2 preemption convdag restarted its part counter at 0 and collided with repos converted before
# the preemption (FileExistsError) -> 502 raw demos left in conv/failed_t4s11_*. Drop the one half-written repo
# (w3_p5, interrupted by the preemption) and convert every failed batch under a new name so101_coord_t4s11_x<i>.
R=/home/USER/v4w/wx/vla_dag; LR=/home/USER/v4w/lerobot
export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=$LR CUDA_VISIBLE_DEVICES=
cd /home/USER/v4w/openpi
[ -d $R/conv/failed_t4s11_w3_p5 ] && rm -rf $LR/so101_coord_t4s11_w3_p5
i=0
for d in $(ls -d $R/conv/failed_t4s11_* | sort); do
  ( rm -rf $LR/so101_coord_t4s11_x$i
    if .venv/bin/python /home/USER/v4w/repo/sim/vla/convert_to_lerobot.py --src $d --repo so101_coord_t4s11_x$i > $R/conv/log_t4s11_x$i.txt 2>&1; then
      echo "x$i ok $(basename $d) $(grep -a LEROBOT_DONE $R/conv/log_t4s11_x$i.txt)"; mkdir -p $R/done; mv $d $R/done/
    else echo "x$i FAILED $(basename $d)"; fi ) &
  i=$((i + 1))
done
wait; echo FIXCONV_DONE $(date -u +%T)
