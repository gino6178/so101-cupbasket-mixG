#!/bin/bash
# prune_ck.sh <checkpoints dir>: each RLinf checkpoint is 16 GB (dcp_checkpoint for resuming + model_state_dict). Keep the
# newest one complete; of the older ones keep only model_state_dict at global steps 30/60/90/120. Loops until "stop" file.
C=$1
while [ ! -f $C/stop ]; do
  new=$(ls -d $C/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n | tail -1)
  for d in $C/global_step_*; do n=${d##*global_step_}; [ "$n" = "$new" ] && continue
    [ -d $d/actor/dcp_checkpoint ] && rm -rf $d/actor/dcp_checkpoint
    case $n in 30|60|90|120) ;; *) rm -rf $d;; esac
  done
  sleep 120
done
