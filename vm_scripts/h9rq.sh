#!/bin/bash
# harness-drift check (12/3): after kc, re-evaluate mixH on the same 320 fixed-sim eps without AEGIS (tag h9r; 12/1: h9n .828)
until grep -q "KC_DONE" ~/kc.out 2>/dev/null; do sleep 30; done
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999; unset NV_TOP_RES EVX; cd ~
CK=/home/USER/v4w/keep/mixH/5999 P=h9r bash ~/evss_na.sh
pkill -f "[s]erve_batch"; echo H9R_DONE
