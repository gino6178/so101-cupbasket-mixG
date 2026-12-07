#!/bin/bash
# g8ngo.sh (11/30): mixG WITHOUT AEGIS (real-robot condition) on fixed sim (substeps 8), 320 eps, P=g8n; then deploy package split for GitHub release.
cd ~; PY=~/v4w/openpi/.venv/bin/python
sed -e 's/^AE=.*/AE="V4_AEGIS=0 BITIDY_CB_SUBSTEPS=8"/' evmx2.sh > evss_na.sh
grep -n '^AE=' evss_na.sh
[ -f ~/g8n.done ] || { CK=/home/USER/v4w/keep/mixG/5999 P=g8n bash evss_na.sh && touch ~/g8n.done; } || { echo FAIL_G8N; exit 1; }
pkill -f '[s]erve_batch'
echo "== substeps 8, seed 5/6"
$PY evsplit.py v6=v8_s5+v8_s6 mixC_AE=m8_s5+m8_s6 mixG_AE=g8_s5+g8_s6 mixG_noAE=g8n_s5+g8n_s6
echo "== substeps 8, seed 7 two-arm"
$PY evsplit.py v6=v8_s7+v8_s7b mixC_AE=m8_s7+m8_s7b mixG_AE=g8_s7+g8_s7b mixG_noAE=g8n_s7+g8n_s7b
python3 -c "
import json
for p in ('v8','m8','g8','g8n'):
    E=[json.loads(l) for t in ('s5','s6','s7','s7b') for l in open(f'/home/USER/v4w/wx/v4rec_{p}_{t}/episodes.jsonl')]
    ej=[e for e in E if e.get('ej',[0])[0]>0]
    print(p,'n',len(E),'succ',round(sum(e['ok'] for e in E)/len(E),3),'eps_with_ejection',len(ej),'failed',sum(not e['ok'] for e in E))"
echo "== failure categories mixG noAE"; python3 failcat2.py g8n | grep -E '^ *[0-9]+ |^eps'
echo EVAL_ALL_DONE
if [ ! -f ~/dep/pack.done ]; then
  rm -rf ~/dep; mkdir -p ~/dep; df -h ~ | tail -1
  tar cf ~/dep/deploy_mixG.tar -C /home/USER/v4w/keep/mixG 5999/params 5999/assets || { echo FAIL_TAR; exit 1; }
  cd ~/dep; md5sum deploy_mixG.tar > deploy_mixG.md5; stat -c '%s %n' deploy_mixG.tar >> deploy_mixG.md5
  split -b 1900M -d -a 2 deploy_mixG.tar deploy_mixG.tar.part && rm deploy_mixG.tar
  md5sum deploy_mixG.tar.part* >> deploy_mixG.md5; touch pack.done; cd ~
fi
cat ~/dep/deploy_mixG.md5
echo G8N_DONE
