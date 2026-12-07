#!/bin/bash
# ejtest.sh: validate the ejection detector: mixC + AEGIS on seed-7 two-arm eps 64 23 4 9 (GPU0, own server 8120)
sed -i 's/for i in range(6)\])/for i in range(ep.script.snap["obj_p"].shape[1])])/' /home/USER/v4w/bimanual/oracle_cup_basket_v4.py
python3 -c "import py_compile;py_compile.compile('/home/USER/v4w/bimanual/oracle_cup_basket_v4.py',doraise=True)" || exit 1
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
rm -f ~/serve8120.log; CUDA_VISIBLE_DEVICES=0 CFG=pi05_so101_coord bash ~/serve.sh /home/USER/v4w/keep/mixC/5999 8120 0.3
until grep -q SERVE_BATCH_READY ~/serve8120.log 2>/dev/null; do grep -q Traceback ~/serve8120.log 2>/dev/null && { echo SERVE_FAIL; exit 1; }; sleep 10; done
t=ejt; rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
CUDA_VISIBLE_DEVICES=0 bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:8120 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=4 \
  V4_EP_LIST="64 23 4 9" SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done
pkill -f '[s]erve_batch.*8120'; echo EJT_DONE
python3 -c "
import json
for l in open('/home/USER/v4w/wx/v4rec_ejt/episodes.jsonl'):
    e=json.loads(l); print(e['ep'], e['ok'], e['t'], 'vmax', e.get('vmax'), 'ej', e.get('ej'))"
grep -a Traceback -A5 /home/USER/v4w/wx/v4rec_ejt.log | head
