#!/bin/bash
# ev4.sh <checkpoint dir> <suffix>: the evaluations of one checkpoint on the 4-GPU VM (the 8-GPU VM keeps training).
#   r<suffix>  real-like execution (servo lag + asynchronous chunks), 240 episodes, seeds 7100-7103
#   p<suffix>  the same with occupied baskets          n<suffix>  synchronous execution as before
#   mix<suffix>_s*  the standard 320 old-look episodes (evss_na.sh)
# Log ~/ev4_<suffix>.out. Ends with EV4_DONE and shutdown +25 (unless ~/NO_SHUTDOWN_EV).
W=/home/USER/v4w; R=/home/USER/real1206; ENVF=$R/tools/realscatD.env
CK=${1:?}; X=${2:?}
RL="V4_POL_LAT=4,6 V4_LAG=0.12,0.24 V4_LAG_D=0,1"; PS="MJ_PRESORT_P=0.25"
fin() { echo "$1 $(date -u +%T)"; pkill -f '[s]erve_batch'; [ -f /home/USER/NO_SHUTDOWN_EV ] || sudo shutdown -h +25; exit 0; }
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 8; }
servers() {
  export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999
  pkill -f '[s]erve_batch'; sleep 3
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $1 811$g 0.35 > /dev/null; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && return 1; sleep 10; done; done
  echo "SERVERS_READY $(date -u +%T)"; }
evnew() {  # evnew <tag> [KEY=VAL...]: 4 x 16 envs x 60 episodes (servers must be up)
  tg=$1; shift
  for g in 0 1 2 3; do rm -rf $W/wx/v4rec_${tg}_$g $W/wx/v4rec_${tg}_$g.log
    REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh ${tg}_$g 100000 $((7100 + g)) V4_REC=0 V4_EPISODES=60 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 "$@"; sleep 20; done
  T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_${tg}_?.log 2>/dev/null | wc -l)" = 4 ]; do sleep 30; [ $(( $(date +%s) - T0 )) -gt 4800 ] && { echo "EVNEW_TIMEOUT $tg"; break; }; done
  killsims
  cat $W/wx/v4rec_${tg}_?.log | grep -a "V4_EP " > ~/evnew_$tg.txt; echo "EVNEW $tg ok $(grep -c 'ok=1' ~/evnew_$tg.txt) / $(wc -l < ~/evnew_$tg.txt) $(date -u +%T)"; }
echo "START_EV4 $(date -u +%T) $CK suffix $X"; sudo shutdown -c 2>/dev/null
[ -d $CK/params ] || fin NO_CKPT
python3 /home/USER/reallike_patch.py $W/bimanual/oracle_cup_basket_v4.py || fin PATCH_FAIL
python3 /home/USER/presort_patch.py $W/repo/sim/mj/run.py || fin PATCH_FAIL
cd /home/USER
servers $CK || fin SERVE_FAIL
evnew r$X $RL
evnew p$X $RL $PS
evnew n$X
pkill -f '[s]erve_batch'
CK=$CK P=mix$X bash /home/USER/evss_na.sh
cd $W/wx && tar czf /home/USER/mix${X}_eps.tgz v4rec_mix${X}_s*/episodes.jsonl $(ls v4rec_r${X}_?/episodes.jsonl v4rec_p${X}_?/episodes.jsonl v4rec_n${X}_?/episodes.jsonl 2>/dev/null)
fin EV4_DONE
