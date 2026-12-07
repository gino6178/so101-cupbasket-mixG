#!/bin/bash
# mixE: mixC ckpt + so101_mixD data (mixB + dg6 + dg7), 6000 steps LR 2e-5 (round-2 recipe), then evmx P=e8
pkill -f '[s]erve_batch.py'; sleep 10
OP=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord
export NV_BASE_CK=/home/USER/v4w/keep/mixC/5999 NV_ASSET=so101_cupbasket_v6
echo "TRAIN_START $(date -u +%T)"
bash ~/train.sh mixE NV_REPO=so101_mixD NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
grep -a Traceback ~/train_mixE.log && { echo TRAIN_FAIL; exit 1; }
C=$OP/mixE/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
echo "TRAIN_DONE $(date -u +%T)"; CK=$C P=e8 bash ~/evmx.sh
cd ~; ~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixC_ae=c6_s5+c6_s6 mixE_ae=e8_s5+e8_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixC_ae_s7=c6_s7+c6_s7b mixE_ae_s7=e8_s7+e8_s7b
~/v4w/openpi/.venv/bin/python dlk.py v6=two_v6 mixC_ae=c6_s7+c6_s7b mixE_ae=e8_s7+e8_s7b
python3 -c "
import json
for t in ('e8_s5','e8_s6','e8_s7','e8_s7b'):
    E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]; f=[e for e in E if not e['ok']]
    print(t,'n',len(E),'fail',len(f),'eps_with_ejection',len(ej),'of_which_failed',sum(not e['ok'] for e in ej))"
echo E8GO_DONE
