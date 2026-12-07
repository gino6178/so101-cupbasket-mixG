#!/bin/bash
# night.sh (11/29, user real-robot test in the morning): after round 4, pick best of mixC/mixE/mixF over all 320 eval
# eps, eval it WITHOUT AEGIS (real stack has no AEGIS), pack params+assets to /tmp/deploy_<best>.tar
until grep -qE 'D9GO_DONE|FAIL|NO_CKPT' ~/dag9go.out; do sleep 60; done
cd ~; B=$(~/v4w/openpi/.venv/bin/python pickbest.py | tee /dev/stderr | awk '/^BEST/{print $2}'); echo "BEST $B"
K=/home/USER/v4w/keep/$B/5999; [ -d $K/params ] || { echo NO_KEEP; exit 1; }
sed -e 's/^AE=.*/AE="V4_AEGIS=0"/' evmx.sh > evna.sh
CK=$K P=na bash evna.sh
P0=$(python3 -c "print({'mixC':'c6','mixE':'e8','mixF':'f9'}['$B'])")
~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 ${B}_aegis=${P0}_s5+${P0}_s6 ${B}_noaegis=na_s5+na_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 ${B}_aegis_s7=${P0}_s7+${P0}_s7b ${B}_noaegis_s7=na_s7+na_s7b
pkill -f '[s]erve_batch'
rm -f /tmp/deploy_*.tar; tar cf /tmp/deploy_$B.tar -C /home/USER/v4w/keep/$B 5999/params 5999/assets && ls -la /tmp/deploy_$B.tar
echo NIGHT_DONE $B
