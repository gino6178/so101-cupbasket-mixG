#!/bin/bash
# evcat_p.sh P=<tag> [CK=<ckpt>] [AEGIS=1]: POLICY on the seed-31 per-category scene lists (cat31.json: bb 84, cc 76, cb 96,
# o2 64, ta 64, s1 32 = 416 eps), fixed sim. With CK it starts its own 4 servers; without CK it uses the servers already
# listening on 8110-8113 (e.g. the DAgger collection's). GPU0: bb + s1, GPU1: cb, GPU2: cc + o2 (first 20), GPU3: ta + o2 rest.
P=${P:?}
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
if [ -n "$CK" ]; then
  pkill -f '[s]erve_batch'; sleep 5
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
  echo SERVERS_READY $(date -u +%T)
fi
AE="BITIDY_CB_SUBSTEPS=8"; [ "${AEGIS:-0}" = 1 ] && AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 BITIDY_CB_SUBSTEPS=8"
run() { g=$1; c=$2; t=${P}_$c; ls=$(python3 -c "import json;print(','.join(map(str,json.load(open('/home/USER/cat31.json'))['$c'])))")
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 V4_EP_LIST=$ls SEED=31 V4_SEED=31 BITIDY_CB_RACK=0 $AE < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 30; done; echo "EVAL_DONE $t $(date -u +%T)"; }
( run 0 bb; run 0 s1 ) & sleep 60
( run 1 cb ) & sleep 60
( run 2 cc; run 2 o2 ) & sleep 60
( run 3 ta ) &
wait; echo CATP_EVAL_DONE $(date -u +%T)
