#!/bin/bash
# ev_at.sh <step> <name>: wait for pirl3's checkpoint global_step_<step>, strip the value head and launch the four standard
# eval shards (evrl.sh) on GPUs 0-3. Log: ~/ev_at_<name>.log
st=$1; name=$2; D=$(cat ~/pirl3_ckdir); W=$D/global_step_$st/actor/model_state_dict/full_weights.pt
until [ -f "$W" ]; do sleep 60; pgrep -f "[t]rain_embodied_agent" > /dev/null || { echo TRAIN_GONE $(date -u +%T); exit 1; }; done
sleep 120   # let the save finish
echo CKPT_READY $(date -u +%T)
/home/USER/ext/RLinf/.venv/bin/python ~/strip_vh.py $W /home/USER/v4w/tmp/${name}_novh.pt || exit 1
g=0; for sh in s5 s6 s7 s7b; do bash ~/evrl.sh $name $g $sh /home/USER/v4w/tmp/${name}_novh.pt; g=$((g+1)); sleep 45; done
echo LAUNCHED $(date -u +%T)
