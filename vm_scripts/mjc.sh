#!/bin/bash
# mjc.sh <tag> <episodes> [KEY=VAL ...]: MuJoCo oracle episodes with the V4 scene env (runs/mj/<tag>/summary.json)
W=/home/USER/v4w
TAG=$1; N=$2; shift 2
set -a; . $W/cb3_geo.env; set +a
export MJ_SO101=$W/carry/ext/sim2real/assets/so101/so101_new_calib.xml MJ_FINRAY_DIR=$W/carry/assets/finray MJ_FINRAY=prb \
  MJ_RAND_BASE=0 MJ_RAND_PHYS=1 MJ_IK_LM=0 OMP_NUM_THREADS=1
for kv in "$@"; do export "$kv"; done
cd $W/repo/sim && timeout 3000 $W/IsaacLabTutorial/.venv/bin/python -m mj.run --episodes $N --seed ${SEED:-11} --workers ${WK:-32} --tag $TAG > $W/repo/runs/mj_$TAG.log 2>&1
echo "$TAG exit=$?"; tail -1 $W/repo/runs/mj_$TAG.log
