#!/bin/bash
# evm5.sh: final eval of m5d (5 cm demos + 5 cm DAgger, from m8d) + AEGIS qp D=0, one server + one sim per GPU:
# GPU0 seed-7 96 two-arm set, GPU1 seed 5 (64 eps), GPU2 seed 6 (64 eps), GPU3 seed-7 repeat
CK=${CK:-/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/m5d/5999}
LIST=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/two7.json'))['two'][:96])))")
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
pkill -f '[s]erve_batch'; sleep 5
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0"
run() { g=$1; t=$2; ss=$3
  case $ss in s7) SE="V4_EP_LIST=$LIST SEED=7 V4_SEED=7";; s5) SE="V4_EPISODES=64 SEED=5 V4_SEED=5";; s6) SE="V4_EPISODES=64 SEED=6 V4_SEED=6";; esac
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 $SE BITIDY_CB_RACK=0 $AE < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"; }
run 0 m5_s7 s7 & run 1 m5_s5 s5 & run 2 m5_s6 s6 & run 3 m5_s7b s7 &
wait; echo ALL_EVAL_DONE $(date -u +%T)
