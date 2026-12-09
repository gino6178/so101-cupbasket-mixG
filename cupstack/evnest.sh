#!/bin/bash
# evnest.sh <ckpt dir> <tag>: cup-on-cup eval of one model, real-like execution (lag + async), 90 s, no AEGIS, 1 GPU.
#   <tag>72 = the 57 true two-arm cup+cup scenes of seed 7200 (same set as mixT / mixU_s3000 on 12/8)
#   <tag>73 = the 64 seed-7300 stack scenes of the forced-offset sweep (teacher 0 mm = .82)
# Final poses from res["fin"] (bias_patch, MJ_AIM_BIAS=0 = no bias, logging only). Log ~/evnest.out.
W=/home/USER/v4w; ENVF=/home/USER/real1206/tools/realscatD.env; CK=$1; T=$2
for f in $CK $W/ckpt/53999 /home/USER/serve.sh /home/USER/catlist2.py /home/USER/nestpol.py; do [ -e $f ] || { echo "MISSING $f"; exit 1; }; done
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 6; }
grep -q nvcomp-bias $W/repo/sim/mj/run.py || { echo NO_BIAS_PATCH; exit 1; }
cd /home/USER; pkill -f '[s]erve_batch'; killsims
if [ ! -s /home/USER/cat7200h.json ]; then
  E=$(tr "\n" " " < /home/USER/harness.env | sed 's/SEED=7100/SEED=7200/g')
  env $E SIMDIR=$W/repo/sim $W/IsaacLabTutorial/.venv/bin/python /home/USER/catlist2.py 7200 2500 > /home/USER/cat7200h.json 2> /home/USER/cat7200h.err
fi
L72=$(python3 -c "import json;d=json.load(open('/home/USER/cat7200h.json'))['cupcup_2arm'];print(','.join(map(str,d[:64])))") || { echo SCAN_FAIL; exit 1; }
L73=$(python3 -c "
import json; d=json.load(open('/home/USER/cat7300.json')); a=d.get('cupcup_2arm', [])[:32] + d.get('cup_on_presorted_1task', [])[:20] + d.get('cup_on_presorted_2arm', [])[:12]; print(','.join(map(str, sorted(a))))")
echo "SCENES 72: $(echo $L72 | tr ',' '\n' | wc -l)  73: $(echo $L73 | tr ',' '\n' | wc -l)"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999
rm -f ~/serve8110.log; CUDA_VISIBLE_DEVICES=0 CFG=pi05_so101_coord bash ~/serve.sh $CK 8110 0.35 > /dev/null
until grep -q SERVE_BATCH_READY ~/serve8110.log 2>/dev/null; do sleep 10; grep -qi "Traceback" ~/serve8110.log && { tail -5 ~/serve8110.log; echo SERVE_FAIL; exit 1; }; done; echo "SERVER_READY $(date -u +%T)"
RL="V4_POL_LAT=4,6 V4_LAG=0.12,0.24 V4_LAG_D=0,1"
for spec in "72|7200|$L72|" "73|7300|$L73|MJ_PRESORT_P=0.5"; do IFS='|' read s seed ls ex <<< "$spec"; t=$T$s
  rm -rf $W/wx/v4rec_$t $W/wx/v4rec_$t.log
  REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=0 WX_N=16 bash ~/recreal.sh $t 100000 $seed V4_REC=0 V4_EP_LIST=$ls V4_POLICY=127.0.0.1:8110 V4_POL_K=10 $RL V4_POL_T=90 MJ_AIM_BIAS=0 $ex
  sleep 25; done
echo "EVAL_LAUNCHED $(date -u +%T)"
T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_${T}7[23].log 2>/dev/null | wc -l)" = 2 ]; do sleep 60; echo "$(date -u +%T) done $(cat $W/wx/v4rec_${T}7[23]/episodes.jsonl 2>/dev/null | wc -l)"; [ $(( $(date +%s) - T0 )) -gt ${TMAX:-4800} ] && break; done
killsims; pkill -f '[s]erve_batch'
python3 /home/USER/nestpol.py $T
echo "EVNEST_DONE $(date -u +%T)"
