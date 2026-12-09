#!/bin/bash
# ev4b.sh: after ev4.sh (suffix T) finished: the real-like 240 episodes of mixT again with a 90 s limit (tag rT90), to
# separate "ran out of the 60 s" from real errors. Log ~/ev4b.out. Ends with EV4B_DONE and shutdown +25.
W=/home/USER/v4w; R=/home/USER/real1206; ENVF=$R/tools/realscatD.env; CK=$W/keep/mixT/11999
until grep -qE "EV4_DONE|NO_CKPT|PATCH_FAIL|SERVE_FAIL" /home/USER/ev4_T.out; do sleep 30; done
sleep 15; sudo shutdown -c 2>/dev/null; echo "START_EV4B $(date -u +%T)"
pkill -f '[s]erve_batch'; pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 8
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999; cd /home/USER
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35 > /dev/null; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do sleep 10; done; done
tg=rT90
for g in 0 1 2 3; do rm -rf $W/wx/v4rec_${tg}_$g $W/wx/v4rec_${tg}_$g.log
  REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recreal.sh ${tg}_$g 100000 $((7100 + g)) V4_REC=0 V4_EPISODES=60 V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_POL_LAT=4,6 V4_LAG=0.12,0.24 V4_LAG_D=0,1 V4_POL_T=90; sleep 20; done
T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_${tg}_?.log 2>/dev/null | wc -l)" = 4 ]; do sleep 30; [ $(( $(date +%s) - T0 )) -gt 5400 ] && break; done
pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; pkill -f '[s]erve_batch'
cat $W/wx/v4rec_${tg}_?.log | grep -a "V4_EP " > ~/evnew_$tg.txt; echo "EVNEW $tg ok $(grep -c 'ok=1' ~/evnew_$tg.txt) / $(wc -l < ~/evnew_$tg.txt) $(date -u +%T)"
cd $W/wx && tar czf /home/USER/rT90_eps.tgz v4rec_rT90_?/episodes.jsonl
echo "EV4B_DONE $(date -u +%T)"; sudo shutdown -h +25
