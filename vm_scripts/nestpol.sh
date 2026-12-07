#!/bin/bash
# nestpol.sh <tag>: the STUDENT (CK, default mixH, no AEGIS = evss_na.sh's condition) on the 93 two-cups-same-basket scenes of
# seeds 21 / 22 (same lists as nestev.sh), fixed sim, policy trace -> ~/v4w/wx/pt_<tag>_<g>, policy-input videos of 2 rows per GPU.
T=$1; CK=${CK:-/home/USER/v4w/keep/mixH/5999}
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
S[0]=21; L[0]=9,47,131,158,201,283,350,397,563,649,659,703,865,889,953,1062,1088,1236,1341,1354,1379,1444,1493
S[1]=21; L[1]=43,90,135,165,252,285,357,510,593,655,691,745,869,952,1020,1074,1130,1337,1343,1355,1384,1465
S[2]=22; L[2]=27,56,120,190,267,355,387,476,553,631,667,741,760,906,944,957,1041,1157,1194,1287,1310,1325,1435,1480
S[3]=22; L[3]=40,100,173,218,277,360,442,524,613,658,677,745,813,911,945,1000,1063,1172,1253,1306,1311,1382,1451,1491
pkill -f '[s]erve_batch'; sleep 5
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
run() { g=$1; t=${T}_$g
  rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log /home/USER/v4w/wx/pt_$t
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 V4_EP_LIST=${L[$g]} SEED=${S[$g]} V4_SEED=${S[$g]} BITIDY_CB_RACK=0 V4_AEGIS=0 BITIDY_CB_SUBSTEPS=8 V4_POLTRACE=/home/USER/v4w/wx/pt_$t V4_POLVID=2 ${EVX:-} < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "EVAL_DONE $t $(date -u +%T)"; }
for g in 0 1 2 3; do run $g & done
wait; pkill -f '[s]erve_batch'; echo NESTPOL_DONE $T $(date -u +%T)
