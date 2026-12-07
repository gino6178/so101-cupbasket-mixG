#!/bin/bash
pkill -f "[v]4res_run"; pkill -f "[i]saaclab train"; sleep 10
echo "left: $(pgrep -fc '[i]saaclab train')"
cp ~/v4res.py ~/v4w/bimanual/v4res.py
mkdir -p ~/v4w/wx/old_r1 && mv ~/v4w/wx/v4res_* ~/v4w/wx/old_r1/ 2>/dev/null
L() { setsid nohup bash ~/v4res_run.sh "$@" > /dev/null 2>&1 < /dev/null & sleep 40; }
L train b_tok1 N=256 IT=60 SEED=5 V4R_ZERO=1 V4R_LOG=128 MJ_TOKEN=1
L train b_tok0 N=256 IT=60 SEED=5 V4R_ZERO=1 V4R_LOG=128
echo launched
