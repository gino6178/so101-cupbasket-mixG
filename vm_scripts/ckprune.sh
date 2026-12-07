#!/bin/bash
# ckprune.sh <run log dir> [keep=3]: disk guard for RLinf SFT / CFG checkpoints on t4 (a pi0.5 CFG checkpoint is 32 GB:
# 24 GB dcp_checkpoint = model + optimizer shards, 8 GB model_state_dict/full_weights.pt).
# Once a checkpoint's full_weights.pt is complete (unchanged for 90 s) its dcp_checkpoint is deleted, and only the newest
# <keep> full_weights.pt stay. No exact resume after this (weights only). Stops when <run log dir>/PRUNE_STOP exists.
D=$1; K=${2:-3}
while [ ! -e $D/PRUNE_STOP ]; do
  for w in $(ls -d $D/*/checkpoints/global_step_*/actor/model_state_dict/full_weights.pt 2>/dev/null); do
    a=$(dirname $(dirname $w))
    # 12/5: only prune once full_weights.pt is a complete torch zip (a save that hit "No space left" leaves a truncated
    # file; pruning the dcp then lost the final step-3000 checkpoint). A truncated file keeps its dcp and is reported.
    if [ -d $a/dcp_checkpoint ] && [ $(( $(date +%s) - $(stat -c %Y $w) )) -gt 90 ]; then
      if python3 -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1])" $w 2>/dev/null; then rm -rf $a/dcp_checkpoint; echo "$(date -u +%T) pruned dcp $a"
      else echo "$(date -u +%T) BAD weights (truncated?) $w, dcp kept; free $(df --output=avail -BG / | tail -1)"; fi
    fi
  done
  n=0
  for s in $(ls -d $D/*/checkpoints/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -rn); do
    c=$(ls -d $D/*/checkpoints/global_step_$s); [ -e $c/actor/model_state_dict/full_weights.pt ] || continue
    [ -d $c/actor/dcp_checkpoint ] && continue
    n=$((n+1)); [ $n -gt $K ] && { rm -rf $c; echo "$(date -u +%T) removed $c"; }
  done
  sleep 30
done
