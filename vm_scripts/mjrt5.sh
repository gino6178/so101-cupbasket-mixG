export WK=40
C="MJ_TOKEN=0 MJ_ROW_MUTEX=0 MJ_COORD=1"
F1="MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_SEGF=lift:0.6:0.35,raise:0.6:0.35,retract:0.8:0.5"
F2="MJ_RETIME=1 MJ_RT_STOP_INTO=descend MJ_RT_AH=0.35 MJ_RT_ALATH=0.7 MJ_RT_JW=0.25"
SEED=13 bash ~/mjc.sh f1s13 128 $C $F1
SEED=13 bash ~/mjc.sh f2s13 128 $C $F2
SEED=13 bash ~/mjc.sh e_c8s13 128 $C
