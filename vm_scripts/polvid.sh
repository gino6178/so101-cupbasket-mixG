#!/bin/bash
# polvid.sh <tag> <port> "<ep list>": policy-input clips (V4_POLVID) for the given SEED=5 episodes, server already up
tag=$1; port=$2; eps=$3; n=$(echo $eps | wc -w)
bash /home/USER/v4go.sh v4rec $tag V4_REC=0 V4_POLICY=127.0.0.1:$port V4_POL_K=10 V4_VIDEO=0 V4_POLVID=$n WX_N=$n \
  V4_EP_LIST="$eps" SEED=5 V4_SEED=5 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$tag.log 2>/dev/null; do sleep 20; done
echo "VID_DONE $tag $(ls /home/USER/v4w/wx/v4rec_$tag/inputs | tr '\n' ' ')"
