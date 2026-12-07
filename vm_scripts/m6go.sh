#!/bin/bash
# m6go.sh (nvcomp 11/28): wait for the dg6 conversion, merge mixB parts + DAgger round-2 parts (t4d6) -> so101_mixC,
# fine-tune from mixBL 6000 steps, then eval (evmx.sh, prefix c6) with AEGIS qp D0.
until [ "$(pgrep -fc '[c]onvdag')" = 0 ]; do sleep 60; done; echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convd6_*.out
bash ~/mixmerge.sh so101_mixC "/home/USER/v4w/lerobot_mix_so101_mixB:mix_p*" "/home/USER/v4w/lerobot:so101_coord_t4d6_*" || exit 1
python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_mixC/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || exit 1
df -h / | tail -1
export NV_BASE_CK=/home/USER/v4w/keep/mixBL/11999 NV_ASSET=so101_cupbasket_v6
bash ~/train.sh mixC NV_REPO=so101_mixC NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
grep -a Traceback ~/train_mixC.log && { echo TRAIN_FAIL; exit 1; }
C=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/mixC/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
echo "TRAIN_DONE $(date -u +%T)"; CK=$C P=c6 bash ~/evmx.sh
cd ~; ~/v4w/openpi/.venv/bin/python evsplit.py v6=v6t+v6s6 mixBL_ae=blae0+blae0_s6 mixC_ae=c6_s5+c6_s6
~/v4w/openpi/.venv/bin/python evsplit.py v6_s7=two_v6 mixBL_ae_s7=two_blae0+two_blae0_r2 mixC_ae_s7=c6_s7+c6_s7b
~/v4w/openpi/.venv/bin/python dlk.py v6=two_v6 mixBL_ae=two_blae0+two_blae0_r2 mixC_ae=c6_s7+c6_s7b
echo M6GO_DONE
