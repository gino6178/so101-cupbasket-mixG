#!/bin/bash
# after dagk.sh finished its 320-ep eval: mixK on the per-category lists (same as the mixH baseline hc)
until grep -q "DAGK_DONE\|_FAIL\|NO_CKPT" ~/dagk.out 2>/dev/null; do sleep 30; done
grep -q DAGK_DONE ~/dagk.out || exit 1
CK=/home/USER/v4w/keep/mixK/5999 P=kc bash ~/evcat_p.sh
pkill -f "[s]erve_batch"; echo KC_DONE
