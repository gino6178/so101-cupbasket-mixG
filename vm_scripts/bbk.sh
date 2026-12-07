#!/bin/bash
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_tc_o2.log 2>/dev/null; do sleep 20; done
P=tk1 CATS=bb G0=3 EXTRA='MJ_STACK_KICK=0.0106,0.0038' bash ~/evcat_t.sh
