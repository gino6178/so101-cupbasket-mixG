#!/bin/bash
# aegdump.sh: one mixG + AEGIS (qp, D 0, substeps 8) run on 16 seed-7 two-arm eps with the V4_AEGIS_DUMP export
cd ~; F=/home/USER/v4w/bimanual/aegis_arm.py
[ -f $F.orig ] || cp $F $F.orig
cp $F.orig $F; ~/v4w/IsaacLabTutorial/.venv/bin/python ~/aegdump_patch.py $F || { echo FAIL_PATCH; exit 1; }
~/v4w/IsaacLabTutorial/.venv/bin/python -c "import mujoco;print('isaac mujoco',mujoco.__version__)"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
pkill -f '[s]erve_batch'; sleep 5; rm -rf ~/aegdump; rm -f ~/serve8110.log
CUDA_VISIBLE_DEVICES=0 CFG=pi05_so101_coord bash ~/serve.sh /home/USER/v4w/keep/mixG/5999 8110 0.35
until grep -q SERVE_BATCH_READY ~/serve8110.log 2>/dev/null; do grep -q Traceback ~/serve8110.log 2>/dev/null && { echo FAIL_SERVE; exit 1; }; sleep 10; done
echo SERVER_READY $(date -u +%T)
t=aegdump; rm -rf /home/USER/v4w/wx/v4rec_$t /home/USER/v4w/wx/v4rec_$t.log
CUDA_VISIBLE_DEVICES=0 bash /home/USER/v4go.sh v4rec $t V4_REC=0 V4_POLICY=127.0.0.1:8110 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 \
  V4_EP_LIST=17,40,66,134,176,217,6,211,64,23,131,135,172,208,235,24 SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 \
  V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 BITIDY_CB_SUBSTEPS=8 V4_AEGIS_DUMP=/home/USER/aegdump < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_$t.log 2>/dev/null; do sleep 20; done
cp $F.orig $F; pkill -f '[s]erve_batch'
grep -a "V4_AEGIS" /home/USER/v4w/wx/v4rec_$t.log | head -3
ls -la ~/aegdump; wc -l ~/aegdump/calls.jsonl
python3 -c "
import json; E=[json.loads(l) for l in open('/home/USER/v4w/wx/v4rec_aegdump/episodes.jsonl')]; print('eps',len(E),'succ',sum(e['ok'] for e in E))"
cd ~ && tar czf aegdump.tgz aegdump && ls -la aegdump.tgz
echo AEGDUMP_DONE
