#!/bin/bash
# d7b.sh (nvcomp 11/28, user "有點太久了能加速嗎"): restart the mixD fine-tune with 3000 steps (cosine decay over 3000,
# so the final ckpt is lr-decayed) instead of 6000, then the same eval/report as dag7go.sh.
pkill -f '[d]ag7go.sh'; pkill -f '[s]cripts/train.py pi05_so101_coord --exp-name=mixD'; sleep 20
until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 5; done; echo "OLD_STOPPED $(date -u +%T)"
OP=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord
export NV_BASE_CK=/home/USER/v4w/keep/mixC/5999 NV_ASSET=so101_cupbasket_v6
bash ~/train.sh mixD NV_REPO=so101_mixD NV_STEPS=3000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
grep -a Traceback ~/train_mixD.log && { echo TRAIN_FAIL; exit 1; }
C=$OP/mixD/2999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
echo "TRAIN_DONE $(date -u +%T)"; CK=$C P=d7 bash ~/evmx.sh
cd ~; ~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixC_ae=c6_s5+c6_s6 mixD_ae=d7_s5+d7_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixC_ae_s7=c6_s7+c6_s7b mixD_ae_s7=d7_s7+d7_s7b
~/v4w/openpi/.venv/bin/python dlk.py v6=two_v6 mixC_ae=c6_s7+c6_s7b mixD_ae=d7_s7+d7_s7b
python3 -c "
import json
for t in ('d7_s5','d7_s6','d7_s7','d7_s7b'):
    E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]; f=[e for e in E if not e['ok']]
    print(t,'n',len(E),'fail',len(f),'eps_with_ejection',len(ej),'of_which_failed',sum(not e['ok'] for e in ej))"
echo D7GO_DONE
