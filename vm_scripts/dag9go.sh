#!/bin/bash
# dag9go.sh (nvcomp 11/28): DAgger round 4 on mixE (+AEGIS qp D0), same 2 cm coordinator teacher (recdag.sh default),
# 12 recorders x <=100 takeover demos (2/3 two-arm-only), convert (t4d9), merge mixB + t4d6 + t4d7 + t4d9 -> so101_mixF,
# fine-tune from mixE 6000 steps, eval (evmx.sh P=f9), split report vs v6 / mixC / mixE.
R=/home/USER/v4w/wx/vla_dag; OP=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord
K=/home/USER/v4w/keep/mixE/5999
until grep -q VID_DONE ~/vide8.out 2>/dev/null; do sleep 30; done
[ -d $K/params ] && [ -d $K/assets ] || { echo KEEP_FAIL; exit 1; }
# free disk: keep copy needs only params+assets; full mixE run dir; merged mixD (rebuilt as part of mixF); prev raw
rm -rf $K/train_state $OP/mixE /home/USER/v4w/lerobot/so101_mixD $R/done $R/prev; df -h / | tail -1
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
mkdir -p $R/prev; for d in $R/dg*; do [ -d "$d" ] && mv "$d" $R/prev/; done; rm -f $R/ALLDONE
pkill -f '[s]erve_batch'; sleep 3
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $K 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY $(date -u +%T)
AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0"
rec() { i=$1; g=$((i % 4)); TW=""; [ $((i % 3)) -ne 2 ] && TW="V4_TWO_ONLY=1"
  CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dg9_$i 100 $((9900 + i)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 $TW $AE; }
for i in $(seq 0 11); do rec $i; sleep 30; done
for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4d9 $w > ~/convd9_$w.out 2>&1 < /dev/null &); done
echo DAG9_LAUNCHED $(date -u +%T)
cnt() { echo $(( $(find $R/dg9_* $R/conv/t4d9* $R/done -name 'ep_*.npz' 2>/dev/null | wc -l) )); }
T0=$(date +%s)
while true; do sleep 600; n=$(cnt); echo "$(date -u +%T) saves=$n"
  [ "$n" -ge 1050 ] && break; [ $(( $(date +%s) - T0 )) -gt 9000 ] && break
  pgrep -f '[v]4go.sh v4rec dg9_' > /dev/null || pgrep -f '[w]x_run' > /dev/null || break; done
bash ~/stop6.sh; echo "DAG9_COLLECT_DONE $(cnt)"
until [ "$(pgrep -fc '[c]onvdag')" = 0 ]; do sleep 60; done; echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convd9_*.out
rm -rf $R/done
bash ~/mixmerge.sh so101_mixF "/home/USER/v4w/lerobot_mix_so101_mixB:mix_p*" "/home/USER/v4w/lerobot:so101_coord_t4d6_*" "/home/USER/v4w/lerobot:so101_coord_t4d7_*" "/home/USER/v4w/lerobot:so101_coord_t4d9_*" || exit 1
python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_mixF/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || exit 1
df -h / | tail -1
export NV_BASE_CK=$K NV_ASSET=so101_cupbasket_v6
bash ~/train.sh mixF NV_REPO=so101_mixF NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
grep -a Traceback ~/train_mixF.log && { echo TRAIN_FAIL; exit 1; }
C=$OP/mixF/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
mkdir -p /home/USER/v4w/keep/mixF/5999 && cp -r $C/params $C/assets /home/USER/v4w/keep/mixF/5999/
echo "TRAIN_DONE $(date -u +%T)"; CK=$C P=f9 bash ~/evmx.sh
cd ~; ~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixC_ae=c6_s5+c6_s6 mixE_ae=e8_s5+e8_s6 mixF_ae=f9_s5+f9_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixC_ae_s7=c6_s7+c6_s7b mixE_ae_s7=e8_s7+e8_s7b mixF_ae_s7=f9_s7+f9_s7b
~/v4w/openpi/.venv/bin/python dlk.py v6=two_v6 mixC_ae=c6_s7+c6_s7b mixE_ae=e8_s7+e8_s7b mixF_ae=f9_s7+f9_s7b
python3 -c "
import json
for t in ('f9_s5','f9_s6','f9_s7','f9_s7b'):
    E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]; f=[e for e in E if not e['ok']]
    print(t,'n',len(E),'fail',len(f),'eps_with_ejection',len(ej),'of_which_failed',sum(not e['ok'] for e in ej))"
echo D9GO_DONE
