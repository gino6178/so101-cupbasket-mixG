#!/bin/bash
# k5go.sh: mixC + AEGIS, replan every 5 control steps (V4_POL_K=5) instead of 10, same 320 eval eps (P=k5)
cd ~; CK=/home/USER/v4w/keep/mixC/5999 P=k5 POLK=5 bash ~/evmx2.sh
~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixC_k10=c6_s5+c6_s6 mixC_k5=k5_s5+k5_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixC_k10_s7=c6_s7+c6_s7b mixC_k5_s7=k5_s7+k5_s7b
sed -i 's/"soupCE": "sp"}/"soupCE": "sp", "mixC_k5": "k5"}/' ~/pickbest.py; ~/v4w/openpi/.venv/bin/python ~/pickbest.py
python3 -c "
import json
for t in ('k5_s5','k5_s6','k5_s7','k5_s7b'):
    E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]; f=[e for e in E if not e['ok']]
    print(t,'n',len(E),'fail',len(f),'eps_with_ejection',len(ej),'of_which_failed',sum(not e['ok'] for e in ej))"
pkill -f '[s]erve_batch'; echo K5_DONE
