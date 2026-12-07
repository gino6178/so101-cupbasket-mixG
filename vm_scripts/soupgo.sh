#!/bin/bash
# soupgo.sh: soup = avg(mixC, mixE) -> keep/soupCE/5999, eval with AEGIS (evmx P=sp), compare all-320 vs mixC / mixE
S=/home/USER/v4w/keep/soupCE/5999; rm -rf /home/USER/v4w/keep/soupCE
cd /home/USER/v4w/openpi && .venv/bin/python ~/soup.py $S /home/USER/v4w/keep/mixC/5999 /home/USER/v4w/keep/mixE/5999 || { echo SOUP_FAIL; exit 1; }
cd ~; CK=$S P=sp bash ~/evmx.sh
~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixC_ae=c6_s5+c6_s6 mixE_ae=e8_s5+e8_s6 soupCE_ae=sp_s5+sp_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixC_ae_s7=c6_s7+c6_s7b mixE_ae_s7=e8_s7+e8_s7b soupCE_ae_s7=sp_s7+sp_s7b
sed -i 's/M = {"mixC": "c6", "mixE": "e8", "mixF": "f9"}/M = {"mixC": "c6", "mixE": "e8", "mixF": "f9", "soupCE": "sp"}/' ~/pickbest.py
~/v4w/openpi/.venv/bin/python ~/pickbest.py
pkill -f '[s]erve_batch'; echo SOUP_DONE
