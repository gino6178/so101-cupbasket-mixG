#!/bin/bash
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_tc_cb.log 2>/dev/null; do sleep 20; done
P=tk4 CATS=bb G0=2 NSC=48 EXTRA='MJ_STACK_UP_BOWL=0.008 MJ_REL_COMP=bs:0.003,0.002' bash ~/evcat_t.sh
