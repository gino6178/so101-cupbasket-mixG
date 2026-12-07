#!/bin/bash
# mix_and_train.sh: build the mixS training set from LeRobot parts and fine-tune pi0.5 from mixH.
# Same steps and settings as the run that produced mixS (as_run/pipe2.sh, stages 3-4), with the paths as variables.
#
#   OPENPI=~/openpi VLA=~/so101-v4-handoff/sim/vla OLD=~/parts_old NEW=~/parts_new REAL=~/parts/real8 \
#   BASE=~/mixH/5999 WORK=/mnt/ssd bash mix_and_train.sh
#
# Needs openpi at commit 215abfb with the SO-101 config + config_coord.py appended (see README.md).
set -e
OPENPI=${OPENPI:?openpi checkout}
VLA=${VLA:?so101-v4-handoff/sim/vla (merge_lerobot.py)}
OLD=${OLD:?folder with the old sim LeRobot parts}
NEW=${NEW:?folder with the new sim LeRobot parts (real-look teacher + takeover)}
REAL=${REAL:?LeRobot part made from the converted real episodes}
BASE=${BASE:?base checkpoint folder (mixH 5999, with params/ and assets/)}
WORK=${WORK:?fast disk with about 250 GB free}
NAME=${NAME:-mixS}; NEW_X=${NEW_X:-2}; REAL_X=${REAL_X:-65}
PY=$OPENPI/.venv/bin/python

# The dataset cache must not land on a small boot disk: the first mixS launch died there with "No space left on device".
export HF_LEROBOT_HOME=$WORK/lerobot HF_DATASETS_CACHE=$WORK/hfcache TMPDIR=$WORK/tmp
mkdir -p $WORK/lerobot $WORK/hfcache $WORK/tmp $WORK/ck

# ---- 1. mix: old sim x1, new sim x NEW_X, real x REAL_X (symlinks), then one merged dataset
M=$WORK/mix_$NAME
[ -e "$M" ] && { echo "$M exists, remove it first"; exit 1; }
[ -e "$WORK/lerobot/so101_$NAME" ] && { echo "$WORK/lerobot/so101_$NAME exists, remove it first"; exit 1; }
mkdir -p $M; k=0
add() { ln -s "$(readlink -f "$1")" $M/mix_p$k; k=$((k + 1)); }
for p in "$OLD"/*/; do add "$p"; done; echo "old sim parts $k"
for rep in $(seq 1 $NEW_X); do for p in "$NEW"/*/; do add "$p"; done; done; echo "+ new sim (x$NEW_X) -> $k"
for i in $(seq 1 $REAL_X); do add "$REAL"; done; echo "+ real (x$REAL_X) -> $k"
$PY $VLA/merge_lerobot.py --root $M --parts 'mix_p*' --out $WORK/lerobot/so101_$NAME 2>&1 | tail -2
python3 -c "import json;i=json.load(open('$WORK/lerobot/so101_$NAME/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])"

# ---- 2. fine-tune (6000 steps, lr 2e-5 cosine, batch 128, no EMA); the batch is split over all visible GPUs
cd $OPENPI
export NV_BASE_CK=$BASE NV_ASSET=so101_cupbasket_v6 NV_REPO=so101_$NAME NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
export WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1
$PY scripts/train.py pi05_so101_coord --exp-name=$NAME --overwrite --checkpoint-base-dir=$WORK/ck 2>&1 | tee $WORK/train_$NAME.log
C=$WORK/ck/pi05_so101_coord/$NAME/5999
[ -d $C/params ] || { echo NO_CKPT; exit 1; }
echo "done: $C/params + $C/assets are what the release contains"
