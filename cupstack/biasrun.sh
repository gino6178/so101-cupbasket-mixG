#!/bin/bash
# biasrun.sh: forced stack-aim error sweep. The exact-state teacher (real-like lag, speed .6, 90 s) stacks cups with a FIXED
# aim error of 0,2,3,4,5,6,8,10 mm (one GPU each), same scenes for every level. Log ~/biasrun.out.
W=/home/USER/v4w; ENVF=/home/USER/real1206/tools/realscatD.env
for f in $ENVF /home/USER/recreal.sh /home/USER/catlist3.py /home/USER/bias_patch.py /home/USER/nestbias.py; do [ -s $f ] || { echo "MISSING $f"; exit 1; }; done
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 6; }
python3 /home/USER/bias_patch.py $W/bimanual/oracle_cup_basket_v4.py $W/repo/sim/mj/run.py || { echo PATCH_FAIL; exit 1; }
cd /home/USER; pkill -f '[s]erve_batch'; killsims
if [ ! -s /home/USER/harness.env ]; then   # the harness' own environment: the layout RNG depends on it
  rm -rf $W/wx/v4rec_envp $W/wx/v4rec_envp.log
  REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=0 WX_N=2 bash ~/recreal.sh envp 100000 7100 V4_REC=0 V4_EPISODES=2 > /dev/null
  for i in $(seq 1 60); do P_=$(pgrep -f '[i]saaclab play' | head -1); [ -n "$P_" ] && break; sleep 2; done; sleep 3
  cat /proc/$P_/environ | tr '\000' '\n' | grep -E '^(MJ_|BITIDY_|WX_|V4_|SEED=)' | grep -v -E '^(V4_POLICY|V4_POL_|V4_REC|V4_EPISODES|WX_N|WX_VLA_DIR|V4_OUT)' > /home/USER/harness.env
  killsims; echo "HARNESS_ENV $(wc -l < /home/USER/harness.env)"
fi
grep -E '^MJ_TRIM' /home/USER/harness.env | tr '\n' ' '; echo
if [ ! -s /home/USER/cat7300.json ]; then
  E=$(cat /home/USER/harness.env | tr '\n' ' ' | sed 's/SEED=7100/SEED=7300/g')
  env $E MJ_PRESORT_P=0.5 SIMDIR=$W/repo/sim $W/IsaacLabTutorial/.venv/bin/python /home/USER/catlist3.py 7300 6000 > /home/USER/cat7300.json 2> /home/USER/cat7300.err
fi
python3 -c "import json; d=json.load(open('/home/USER/cat7300.json')); print('SCAN', {k: len(v) for k, v in d.items() if isinstance(v, list)})" || { tail -3 /home/USER/cat7300.err; echo SCAN_FAIL; exit 1; }
LS=$(python3 -c "
import json; d=json.load(open('/home/USER/cat7300.json')); a=d.get('cupcup_2arm', [])[:32] + d.get('cup_on_presorted_1task', [])[:20] + d.get('cup_on_presorted_2arm', [])[:12]; print(','.join(map(str, sorted(a))))")
echo "SCENES $(echo $LS | tr ',' '\n' | wc -l)"
TL="V4_LAG=0.12,0.24 V4_LAG_D=0,1 V4_SPEED=0.6 V4_EP_T=90"
NGPU=${NGPU:-8}; BATCH=${BATCH:-8}; k=0
for grp in "${LEVELS1:-0 2 3 4 5 6 8 10}" "${LEVELS2:-}"; do
  [ -z "$grp" ] && continue
  for b in $grp; do
    M=$(python3 -c "print($b / 1000)")
    rm -rf $W/wx/v4rec_bias$b $W/wx/v4rec_bias$b.log
    REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=$((k % NGPU)) WX_N=${WXN:-24} bash ~/recreal.sh bias$b 100000 7300 V4_REC=0 V4_EP_LIST=$LS MJ_AIM_BIAS=$M MJ_PRESORT_P=0.5 $TL
    k=$((k + 1)); sleep 20; done
  NB=$(echo $grp | wc -w); echo "BIAS_LAUNCHED [$grp] $(date -u +%T)"
  T0=$(date +%s); until [ "$(for b in $grp; do grep -al WX_EXIT $W/wx/v4rec_bias$b.log 2>/dev/null; done | wc -l)" = $NB ]; do sleep 60; echo "$(date -u +%T) done $(cat $W/wx/v4rec_bias*/episodes.jsonl 2>/dev/null | wc -l)"; [ $(( $(date +%s) - T0 )) -gt ${TMAX:-3000} ] && break; done
  killsims
done
killsims
python3 /home/USER/nestbias.py
echo "BIASRUN_DONE $(date -u +%T)"
