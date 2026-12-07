#!/bin/bash
# sstest.sh (11/30, user OK'd sim fix): mixC + AEGIS on 16 seed-7 eps that ejected before, Newton substeps 2 (default) / 4 / 8
LIST="17 40 66 134 176 217 6 211 64 23 131 135 172 208 235 24"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
pkill -f '[s]erve_batch'; sleep 5
for g in 0 1 2; do rm -f ~/serve812$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh /home/USER/v4w/keep/mixC/5999 812$g 0.35; done
for g in 0 1 2; do until grep -q SERVE_BATCH_READY ~/serve812$g.log 2>/dev/null; do grep -q Traceback ~/serve812$g.log 2>/dev/null && { echo SERVE_FAIL; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
run() { g=$1; ss=$2; t=ss$ss; rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$g bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:812$g V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 \
    V4_EP_LIST="$LIST" SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 BITIDY_CB_SUBSTEPS=$ss < /dev/null > /dev/null 2>&1
  until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done; echo "DONE $t wall $(( $(date +%s) - t0 ))s"; }
run 0 2 & run 1 4 & run 2 8 & wait
pkill -f '[s]erve_batch'
python3 -c "
import json
for t in ('ss2','ss4','ss8'):
    try: E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    except Exception as x: print(t,x); continue
    ej=sum(e.get('ej',[0])[0]>0 for e in E); vm=sorted(round(e.get('vmax',0),2) for e in E)
    print(t,'n',len(E),'succ',sum(e['ok'] for e in E),'ejected_eps',ej,'vmax_med',vm[len(vm)//2],'vmax_max',vm[-1])"
for t in ss2 ss4 ss8; do grep -a Traceback -A3 /home/USER/v4w/wx/v4rec_$t.log | head -5; grep -a 'num_substeps\|substep' /home/USER/v4w/wx/v4rec_$t.log | head -2; done
echo SSTEST_DONE
