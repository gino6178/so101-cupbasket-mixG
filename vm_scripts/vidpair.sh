#!/bin/bash
# fine-tuned (server 8102 already up) then the colleague's 29999 baseline, same episodes
EPS="1 40 63 0 25 5 32 21"
bash ~/polvid.sh ftq_vid 8102 "$EPS"
pkill -f '[s]erve_batch.py.*--port 8102'; sleep 5
bash ~/serve.sh /home/USER/v4w/ckpt/29999 8101 0.3
until grep -q SERVE_BATCH_READY ~/serve8101.log; do sleep 10; done
bash ~/polvid.sh pi05_vid 8101 "$EPS"
pkill -f '[s]erve_batch.py.*--port 8101'
echo PAIR_DONE
