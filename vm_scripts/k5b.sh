#!/bin/bash
# k5b.sh (11/29 morning, real-robot test): mixC replan every 5 steps. Part 1 WITHOUT AEGIS (real stack) vs na (K=10 no AEGIS);
# part 2 with AEGIS vs c6. Each part skipped if its marker exists (resume after spot preemption).
cd ~; PY=~/v4w/openpi/.venv/bin/python
if [ ! -f ~/k5n.done ]; then
  sed -e 's/^AE=.*/AE="V4_AEGIS=0"/' evmx2.sh > evna2.sh
  CK=/home/USER/v4w/keep/mixC/5999 P=k5n POLK=5 bash evna2.sh || { echo FAIL_K5N; exit 1; }
  touch ~/k5n.done
fi
$PY evsplit.py v6=v6t+v6s6 mixC_noae_k10=na_s5+na_s6 mixC_noae_k5=k5n_s5+k5n_s6
$PY evsplit.py v6_s7=two_v6 mixC_noae_k10_s7=na_s7+na_s7b mixC_noae_k5_s7=k5n_s7+k5n_s7b
echo K5N_DONE
if [ ! -f ~/k5a.done ]; then
  CK=/home/USER/v4w/keep/mixC/5999 P=k5 POLK=5 bash evmx2.sh || { echo FAIL_K5A; exit 1; }
  touch ~/k5a.done
fi
$PY evsplit.py v6=v6t+v6s6 mixC_ae_k10=c6_s5+c6_s6 mixC_ae_k5=k5_s5+k5_s6
$PY evsplit.py v6_s7=two_v6 mixC_ae_k10_s7=c6_s7+c6_s7b mixC_ae_k5_s7=k5_s7+k5_s7b
grep -q mixC_k5 pickbest.py || sed -i 's/"soupCE": "sp"}/"soupCE": "sp", "mixC_k5": "k5"}/' pickbest.py; $PY pickbest.py
python3 -c "
import json
for t in ('k5n_s5','k5n_s6','k5n_s7','k5n_s7b','k5_s5','k5_s6','k5_s7','k5_s7b'):
    E=[json.loads(l) for l in open(f'/home/USER/v4w/wx/v4rec_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]
    print(t,'n',len(E),'succ',round(sum(e['ok'] for e in E)/len(E),3),'eps_with_ejection',len(ej))"
pkill -f '[s]erve_batch'; echo K5_DONE
