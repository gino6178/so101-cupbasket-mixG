#!/bin/bash
# ss8go.sh (11/30, sim fix): Newton substeps 8 (contact solref 2 ms no longer clamped to 2*dt). Full 320-ep eval:
# mixC + AEGIS (P=m8) then v6 as before without AEGIS (P=v8). Same eps / seeds as the substeps-2 evals.
cd ~; PY=~/v4w/openpi/.venv/bin/python
sed -e 's/^AE="\(.*\)"/AE="\1 BITIDY_CB_SUBSTEPS=8"/' evmx2.sh > evss_ae.sh
sed -e 's/^AE=.*/AE="BITIDY_CB_SUBSTEPS=8"/' evmx2.sh > evss_v6.sh
grep -n '^AE=' evss_ae.sh evss_v6.sh
[ -f ~/m8.done ] || { CK=/home/USER/v4w/keep/mixC/5999 P=m8 bash evss_ae.sh && touch ~/m8.done; } || { echo FAIL_M8; exit 1; }
echo M8_DONE $(date -u +%T)
[ -f ~/v8.done ] || { CK=/home/USER/v4w/ckpt/53999 P=v8 bash evss_v6.sh && touch ~/v8.done; } || { echo FAIL_V8; exit 1; }
pkill -f '[s]erve_batch'
echo "== substeps 2 (old sim)"
$PY evsplit.py v6=v6t+v6s6 mixC=c6_s5+c6_s6
$PY evsplit.py v6_s7=two_v6 mixC_s7=c6_s7+c6_s7b
echo "== substeps 8 (fixed sim)"
$PY evsplit.py v6=v8_s5+v8_s6 mixC=m8_s5+m8_s6
$PY evsplit.py v6_s7=v8_s7+v8_s7b mixC_s7=m8_s7+m8_s7b
python3 -c "
import json
for p in ('m8','v8'):
    E=[json.loads(l) for t in ('s5','s6','s7','s7b') for l in open(f'/home/USER/v4w/wx/v4rec_{p}_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]
    print(p,'n',len(E),'succ',round(sum(e['ok'] for e in E)/len(E),3),'eps_with_ejection',len(ej),'failed',sum(not e['ok'] for e in E))"
echo "== failure categories mixC"; python3 failcat2.py m8 | grep -E '^ *[0-9]+ |^eps'
echo "== failure categories v6";  python3 failcat2.py v8 | grep -E '^ *[0-9]+ |^eps'
echo SS8_DONE
