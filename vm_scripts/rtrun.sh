#!/bin/bash
# rtrun.sh "<extra env>" "<python args>": run a script under the MuJoCo V4 env on the VM
cd /home/USER/v4w && set -a && . ./cb3_geo.env && set +a
export MJ_SO101=/home/USER/v4w/carry/ext/sim2real/assets/so101/so101_new_calib.xml MJ_FINRAY_DIR=/home/USER/v4w/carry/assets/finray MJ_FINRAY=prb MJ_RAND_BASE=0 MJ_RAND_PHYS=1 MJ_IK_LM=0 MJ_COORD=1 MJ_TOKEN=0 MJ_ROW_MUTEX=0
for kv in $1; do export "$kv"; done
cd repo/sim && timeout 900 /home/USER/v4w/IsaacLabTutorial/.venv/bin/python $2
