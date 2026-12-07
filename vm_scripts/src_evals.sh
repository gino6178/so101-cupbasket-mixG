#!/bin/bash
# where do bumps come from: oracle vs BC-only vs (already done) BC+residual; DR on, 3cm sep
X="BITIDY_CB_LOG=1 BITIDY_CB_OBJ_SEP=0.03"
env $X BITIDY_SCRIPT=oracle_cup_basket_v2:CupBasketScriptV2 bash ~/dr_eval.sh ~/cbdr3b_final.pt src_oracle on 1024
env $X BITIDY_SCRIPT=bcrnn:BCRNNScript bash ~/dr_eval.sh ~/cbdr3b_final.pt src_bc on 1024
env $X BITIDY_SCRIPT=oracle_cup_basket_v2:CupBasketScriptV2 bash ~/dr_eval.sh ~/cbdr3b_final.pt src_oracle_off off 1024
echo SRC_DONE > ~/src_evals.done
