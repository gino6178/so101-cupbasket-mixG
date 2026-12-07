#!/bin/bash
# after_mixr.sh: when mixr.sh has finished, run the attribution replays (mixH, mixR) and then shut down
W=/home/USER/v4w; R=/home/USER/real1206
until grep -qE "ALL_DONE|FAIL|NO_CKPT|BAD_DISK|DISK_MOUNTED" /home/USER/mixr.out; do sleep 30; done
sleep 5; sudo shutdown -c
cd $W/openpi; export HOME=$W TMPDIR=$W/tmp NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999 XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 CUDA_VISIBLE_DEVICES=0
pkill -f "[s]erve_batch"; sleep 5
for m in mixH mixR; do [ -d $W/keep/$m/5999/params ] && .venv/bin/python $R/tools/replay4.py $R/x $W/keep/$m/5999 $R/replay4_$m.npz > $R/replay4_$m.log 2>&1; tail -1 $R/replay4_$m.log; done
echo "AFTER_DONE $(date -u +%T)"
[ -f /home/USER/NO_SHUTDOWN ] || sudo shutdown -h +25
