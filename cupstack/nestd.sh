#!/bin/bash
# nestd.sh: true two-arm cup+cup scenes (seed 7200, scanned with the harness environment), real-like execution, 90 s:
#   nU = mixU step 3000 alone, nV = mixT alone (both traced -> final cup poses), nB = mixU + closed-loop teacher finish
W=/home/USER/v4w; ENVF=/home/USER/real1206/tools/realscatD.env
E=$(tr "\n" " " < /home/USER/harness.env | sed 's/SEED=7100/SEED=7200/g')
env $E SIMDIR=$W/repo/sim $W/IsaacLabTutorial/.venv/bin/python /home/USER/catlist2.py 7200 2500 > /home/USER/cat7200h.json 2> /home/USER/cat7200h.err
python3 -c "import json; d=json.load(open('/home/USER/cat7200h.json')); print('SCAN', {k: len(v) for k, v in d.items() if isinstance(v, list)})"
LS=$(python3 -c "import json;d=json.load(open('/home/USER/cat7200h.json'))['cupcup_2arm'];print(','.join(map(str,d[:64])))")
RL="V4_POL_LAT=4,6 V4_LAG=0.12,0.24 V4_LAG_D=0,1"
AS="V4_DAGGER=1 V4_DG_EVT=40,40 V4_DG_EVT_R=0.03,0.03 V4_DG_TMAX=70 V4_SPEED=0.6 V4_EP_T=90"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999; cd /home/USER; pkill -f '[s]erve_batch'; pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 5
for g in 0 1; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $W/keep/mixU_s3000 811$g 0.35 > /dev/null; done
rm -f ~/serve8112.log; CUDA_VISIBLE_DEVICES=2 CFG=pi05_so101_coord bash ~/serve.sh $W/keep/mixT/11999 8112 0.35 > /dev/null
for g in 0 1 2; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do sleep 10; done; done; echo "SERVERS_READY $(date -u +%T)"
k=0
for spec in "nU|" "nB|$AS" "nV|"; do t=${spec%%|*}; ex=${spec#*|}
  rm -rf $W/wx/v4rec_$t $W/wx/v4rec_$t.log $W/wx/ptrace_$t
  REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=$k WX_N=16 bash ~/recreal.sh $t 100000 7200 V4_REC=0 V4_EP_LIST=$LS V4_POLICY=127.0.0.1:811$k V4_POL_K=10 $RL V4_POL_T=90 V4_POLTRACE=$W/wx/ptrace_$t $ex
  k=$((k + 1)); sleep 25; done
T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_n[UBV].log 2>/dev/null | wc -l)" = 3 ]; do sleep 30; [ $(( $(date +%s) - T0 )) -gt 3600 ] && break; done
pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; pkill -f '[s]erve_batch'
for t in nU nB nV; do echo "HARNESS $t ok $(grep -a 'V4_EP ' $W/wx/v4rec_$t.log | grep -c 'ok=1') / $(grep -a -c 'V4_EP ' $W/wx/v4rec_$t.log)"; done
python3 /home/USER/nestcount2.py
echo "NESTD_DONE $(date -u +%T)"
