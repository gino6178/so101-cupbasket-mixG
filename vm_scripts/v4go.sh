#!/bin/bash
# v4go.sh <mode> <tag> [KEY=VAL...]: handoff wx_run.sh with HOME=~/v4w (isolated copy)
W=/home/USER/v4w; mkdir -p $W/tmp
export TMPDIR=$W/tmp HOME=$W PATH=/home/USER/.local/bin:$PATH UV_NO_SYNC=1 UV_CACHE_DIR=/home/USER/.cache/uv
M=$1; T=$2; shift 2
BGA=""; [ -d $W/assets_bg ] && BGA="WX_BG=$W/assets_bg"
bash $W/bimanual/wx_run.sh $M $T V4_REPO=$W/repo MJ_SO101=$W/carry/ext/sim2real/assets/so101/so101_new_calib.xml \
  MJ_FINRAY_DIR=$W/carry/assets/finray WX_FINRAY_DIR=$W/repo/cad/finray/usd WX_FINRAY_PRB_DIR=$W/repo/cad/finray/prb \
  WX_ENVFILE=$W/cb3_geo.env $BGA MJ_RAND_PHYS=1 "$@"
