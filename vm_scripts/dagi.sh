#!/bin/bash
# dagi.sh (12/1, user "2" = model input 448): hi-res top image round. DAgger collection as mixH's round (teacher v9
# MJ_TRIM_TOL=0.002, fixed sim BITIDY_CB_SUBSTEPS=8, student mixH + AEGIS qp D0 takes over at U(2,30) s) but the recorder
# stores the top image as the 448 x 392 workspace window of a 1280 x 720 render (V4_TOPHI; the 224 px student still gets
# the old frame: V4_POL_TOPLO=1). 12 recorders x <= 100 demos (6 two-cups-same-basket scenes, seeds 9200-9205) -> t4s10.
# Merge (hard links) mixH's parts + t4s10 twice -> so101_mixI; fine-tune from mixH 6000 steps with NV_TOP_RES=392x448
# (old 320 x 180 frames are cropped to the same window + upscaled); eval on the fixed sim without AEGIS (i10n), the 93
# nest scenes (i1), with AEGIS (i10). Stage markers ~/si.*.done let a relaunch after spot preemption resume.
W=/home/USER/v4w; R=$W/wx/vla_dag; OP=$W/openpi/checkpoints/pi05_so101_coord; PY=$W/openpi/.venv/bin/python; LR=$W/lerobot
K=$W/keep/mixH/5999; SS="BITIDY_CB_SUBSTEPS=8"; TR="MJ_TRIM_TOL=0.002"; RES=392x448; HI="V4_TOPHI=$RES WX_TOP_RES=1280x720"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999
NEST[0]=43,50,57,152,153,166,197,240,246,265,268,281,309,312,324,332,348,355,376,381,394,407,419,425,454,463,553,673,712,755,767,796,830,850,859,964,985,994,1054,1097,1135,1149,1162,1163,1175,1190,1197,1224,1225,1239,1342,1343,1353,1416,1420,1435,1475,1491,1493,1545,1564,1581,1616,1652,1676,1717,1737,1738,1805,1824,1867,1913,1939,1940,2017,2022,2037,2058,2069,2088,2100,2112,2116,2120,2122,2188,2218,2224,2229,2270,2283,2287,2305,2338,2362,2396,2398,2417,2420,2475,2509,2519,2617,2653,2694,2718,2724,2748,2765,2831,2833,2851,2876,2909,2947,2963,2964,2984,2986,2989,2992,2993,3007,3022,3086,3096,3098,3146,3155,3184,3185,3188,3213,3215,3253,3273,3288,3315,3331,3334,3368,3438,3441,3454,3495,3534,3539,3547,3576,3629,3632,3643,3678,3747,3776,3786,3792,3796,3846,3851,3921,3937,3949,4000,4092,4097,4109,4113,4124,4172,4187,4208,4229,4251,4262,4263,4266,4304,4320,4364,4407,4444,4497,4503,4537,4564,4573
NEST[1]=17,66,165,198,217,230,250,289,321,338,378,402,405,406,408,417,419,422,448,484,486,554,599,621,624,699,703,722,727,744,777,834,940,999,1031,1041,1063,1068,1078,1083,1091,1099,1117,1161,1175,1183,1229,1286,1297,1317,1320,1348,1437,1442,1458,1459,1516,1520,1527,1549,1564,1650,1692,1727,1740,1760,1777,1790,1799,1821,1976,1984,2001,2013,2014,2016,2035,2125,2127,2163,2199,2206,2230,2235,2248,2302,2308,2327,2331,2357,2361,2379,2384,2388,2393,2395,2405,2442,2465,2503,2591,2592,2594,2602,2673,2728,2784,2788,2809,2815,2827,2849,2957,2994,2995,3004,3016,3018,3030,3040,3073,3083,3101,3123,3133,3180,3212,3216,3232,3248,3267,3323,3335,3350,3358,3397,3403,3480,3503,3534,3544,3595,3596,3621,3661,3671,3711,3716,3726,3779,3796,3813,3822,3827,3855,3863,3898,3938,3941,3957,3996,4015,4075,4088,4093,4121,4127,4144,4150,4187,4188,4224,4303,4307,4336,4453,4465,4504,4594
NEST[2]=33,75,97,181,188,195,197,277,297,345,356,362,406,435,440,448,451,455,493,522,569,571,585,594,645,691,707,712,728,792,814,840,879,953,965,967,1046,1054,1118,1129,1134,1135,1145,1149,1154,1166,1173,1181,1189,1238,1261,1274,1353,1388,1409,1414,1419,1422,1443,1467,1492,1505,1547,1553,1555,1714,1718,1745,1774,1792,1839,1865,1869,1870,1882,1894,1896,1947,1956,1963,1977,2032,2038,2105,2140,2203,2217,2219,2264,2314,2386,2408,2422,2438,2443,2447,2456,2458,2462,2510,2517,2564,2570,2589,2632,2657,2685,2726,2739,2744,2818,2826,2854,2875,2884,2936,2943,3110,3121,3136,3149,3155,3157,3226,3250,3283,3287,3303,3305,3325,3328,3390,3401,3413,3420,3449,3507,3517,3519,3545,3580,3592,3621,3636,3649,3683,3697,3698,3702,3704,3735,3749,3782,3809,3815,3882,3932,3949,3952,4021,4064,4093,4146,4164,4175,4193,4202,4230,4243,4252,4271,4282,4345,4357,4409,4419,4431,4453,4463,4505,4550,4557,4580,4599
NEST[3]=47,49,99,100,114,163,167,203,207,235,287,297,328,337,423,425,427,450,475,494,509,540,572,620,635,689,782,815,822,839,872,895,904,959,997,998,1017,1022,1023,1052,1132,1134,1138,1139,1144,1176,1202,1245,1255,1330,1345,1404,1424,1574,1594,1602,1645,1699,1739,1754,1861,1862,1893,1963,2020,2057,2105,2144,2204,2214,2240,2306,2320,2338,2342,2349,2383,2386,2414,2419,2425,2440,2556,2563,2575,2582,2602,2658,2725,2772,2789,2794,2829,2838,2848,2898,2917,2927,2931,2980,3121,3123,3199,3210,3254,3285,3360,3366,3376,3391,3412,3450,3481,3501,3512,3537,3539,3589,3593,3606,3657,3659,3661,3717,3720,3754,3765,3773,3799,3803,3815,3836,3861,3875,3879,3897,3912,3913,3941,3945,3948,3958,3960,3971,3974,3984,4038,4069,4072,4078,4095,4112,4148,4178,4224,4236,4277,4296,4333,4334,4364,4366,4375,4403,4484,4536,4550,4558,4581,4589,4596
NEST[4]=99,116,142,172,192,227,249,302,305,318,356,369,399,422,447,464,500,513,528,541,544,545,547,649,679,760,772,781,809,812,819,842,860,894,910,927,961,1018,1023,1041,1050,1067,1068,1074,1132,1139,1144,1181,1216,1219,1226,1232,1252,1294,1327,1337,1343,1344,1347,1397,1399,1568,1598,1620,1621,1622,1634,1644,1667,1669,1709,1788,1802,1806,1807,1817,1819,1824,1825,1844,1884,1895,1896,1925,1930,1940,1949,1954,1976,2060,2091,2112,2116,2145,2171,2190,2195,2268,2290,2328,2337,2405,2461,2492,2529,2546,2570,2571,2587,2589,2593,2602,2641,2655,2659,2660,2683,2699,2705,2736,2775,2779,2783,2820,2880,2895,2898,2947,2955,2997,3004,3080,3102,3104,3136,3139,3149,3169,3214,3215,3219,3244,3276,3283,3304,3336,3430,3437,3478,3574,3589,3601,3669,3674,3679,3716,3720,3725,3732,3759,3764,3796,3808,3814,3825,3861,3867,3882,3892,3896,3903,3917,3937,4001,4008,4029,4031,4051,4056,4076,4081,4120,4123,4145,4151,4158,4161,4210,4227,4254,4262,4267,4338,4375,4430,4432,4477,4479,4489,4494,4530,4561,4582,4594
NEST[5]=10,45,80,135,152,153,177,227,234,248,249,274,350,359,372,380,398,402,423,441,485,509,520,547,560,568,569,587,605,640,659,665,686,728,743,744,748,773,801,851,859,866,929,954,961,966,990,1019,1020,1058,1081,1116,1133,1143,1183,1212,1214,1221,1229,1238,1252,1258,1272,1292,1320,1321,1346,1367,1405,1501,1561,1571,1576,1648,1654,1726,1756,1796,1799,1810,1836,1846,1852,1942,1944,1949,1969,1971,2019,2039,2079,2112,2130,2154,2168,2197,2199,2218,2234,2239,2279,2287,2319,2324,2342,2374,2446,2456,2482,2528,2575,2599,2606,2642,2687,2723,2753,2789,2795,2805,2844,2865,2882,2894,2913,2915,3010,3018,3068,3121,3148,3167,3193,3199,3204,3222,3223,3251,3303,3347,3417,3433,3459,3491,3503,3523,3524,3527,3531,3532,3537,3584,3602,3632,3651,3686,3705,3706,3725,3736,3746,3764,3768,3773,3823,3847,3958,3989,4003,4022,4111,4120,4143,4149,4157,4195,4201,4228,4231,4251,4256,4327,4331,4348,4363,4375,4387,4429,4442,4452,4459,4492,4522,4593
cnt() { find $R/dgi_* $R/conv/t4s10* $R/done -name 'ep_*.npz' 2>/dev/null | wc -l; }
grep -q TRIM_TG_MAX $W/repo/sim/mj/run.py || { echo NO_TRIM_PATCH; exit 1; }
grep -q nvcomp-hires $W/bimanual/vla_record.py && grep -q nvcomp-hires $W/openpi/src/openpi/transforms.py && grep -q EVX ~/evss_na.sh || { echo NO_HIRES_PATCH_FAIL; exit 1; }
if [ ! -f ~/si.collect.done ]; then
  [ -d $K/params ] || { echo NO_MIXH_FAIL; exit 1; }
  if [ "$(cnt)" = 0 ]; then mkdir -p $R/prev; for d in $R/dgh_* $R/hit0; do [ -d "$d" ] && mv "$d" $R/prev/; done
    rm -rf $LR/so101_hitest $LR/so101_hit0_p0 $W/lerobot_mix_hitest $R/done; fi
  rm -f $R/ALLDONE; df -h / | tail -1
  pkill -f '[s]erve_batch'; sleep 3
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $K 811$g 0.35; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
  echo SERVERS_READY $(date -u +%T)
  AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 $SS $TR $HI V4_POL_TOPLO=1"
  n0=$(cnt); left=$(( (1050 - n0) / 12 + 1 )); [ $left -gt 100 ] && left=100
  rec() { i=$1; g=$((i % 4)); EX=""
    if [ $i -lt 6 ]; then L=${NEST[$i]}; [ $n0 -gt 0 ] && L=$(echo $L | tr ',' '\n' | tac | paste -sd,); EX="V4_EP_LIST=$L"; sd=$((9200 + i))
    else sd=$((9206 + i + n0)); [ $((i % 3)) -ne 2 ] && EX="V4_TWO_ONLY=1"; fi
    CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dgi_${i}_$n0 $left $sd V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 $EX $AE; }
  for i in $(seq 0 11); do rec $i; sleep 30; done
  for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s10 $w > ~/convs10_$w.out 2>&1 < /dev/null &); done
  echo COLLECT_LAUNCHED $(date -u +%T) have $n0
  T0=$(date +%s)
  while true; do sleep 600; n=$(cnt); echo "$(date -u +%T) saves=$n free=$(df -h / | tail -1 | awk '{print $4}')"
    [ "$n" -ge 1050 ] && break; [ $(( $(date +%s) - T0 )) -gt 12600 ] && break
    pgrep -f '[v]4go.sh v4rec dgi_' > /dev/null || pgrep -f '[w]x_run' > /dev/null || break; done
  bash ~/stop6.sh; echo "COLLECT_DONE $(cnt)"; touch ~/si.collect.done
fi
if [ ! -f ~/si.conv.done ]; then
  touch $R/ALLDONE
  pgrep -fc '[c]onvdag' > /dev/null || for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s10 $w > ~/convs10_$w.out 2>&1 < /dev/null &); done
  sleep 30; until [ "$(pgrep -fc '[c]onvdag')" = 0 ]; do sleep 60; done; echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convs10_*.out
  rm -rf $R/done
  M=$W/lerobot_mix_so101_mixI; rm -rf $M $LR/so101_mixI; mkdir -p $M; k=0
  for spec in "$W/lerobot_mix_so101_mixB:mix_p*" "$LR:so101_coord_t4d6_*" "$LR:so101_coord_t4s8_*" "$LR:so101_coord_t4s9_*" "$LR:so101_coord_t4s10_*" "$LR:so101_coord_t4s10_*"; do
    d=${spec%%:*}; g=${spec#*:}; for p in $(cd $d && ls -d $g 2>/dev/null); do ln -s $d/$p $M/mix_p$k; k=$((k+1)); done; done
  echo "parts $k"
  ( cd $W/openpi; export HOME=$W HF_LEROBOT_HOME=$LR; .venv/bin/python $W/repo/sim/vla/merge_lerobot.py --root $M --parts 'mix_p*' --out $LR/so101_mixI --link 2>&1 | tail -2 ) | grep MERGE_DONE || { echo MERGE_FAIL; exit 1; }
  python3 -c "import json;i=json.load(open('$LR/so101_mixI/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || exit 1
  touch ~/si.conv.done; df -h / | tail -1
fi
if [ ! -f ~/si.train.done ]; then
  export NV_BASE_CK=$K NV_ASSET=so101_cupbasket_v6 NV_TOP_RES=$RES NV_IMG_DUMP=/home/USER/hib_mixI
  if [ -d $OP/mixI ] && ls $OP/mixI | grep -qE '^[0-9]+$'; then ( cd $W/openpi; export HOME=$W TMPDIR=$W/tmp HF_LEROBOT_HOME=$LR WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_mixI NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
      rm -rf $OP/mixI/*.orbax-checkpoint-tmp-*; mv /home/USER/train_mixI.log /home/USER/train_mixI_prev.log
      setsid nohup .venv/bin/python scripts/train.py pi05_so101_coord --exp-name=mixI --resume > /home/USER/train_mixI.log 2>&1 < /dev/null & ); echo TRAIN_RESUMED
  else fr=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "$fr" -ge 64 ] || { echo "DISK_LOW_FAIL $fr"; exit 1; }
    bash ~/train.sh mixI NV_REPO=so101_mixI NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64; fi
  sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
  grep -a Traceback ~/train_mixI.log && { echo TRAIN_FAIL; exit 1; }
  C=$OP/mixI/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
  mkdir -p $W/keep/mixI/5999 && cp -r $C/params $C/assets $W/keep/mixI/5999/ && touch ~/si.train.done
  echo "TRAIN_DONE $(date -u +%T)"
fi
export HOME=/home/USER NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=$W/ckpt/53999 NV_TOP_RES=$RES EVX="$HI"; cd ~
CKI=$W/keep/mixI/5999
if [ ! -f ~/si.evaln.done ]; then CK=$CKI P=i10n bash ~/evss_na.sh && touch ~/si.evaln.done; fi
if [ ! -f ~/si.nest.done ]; then CK=$CKI bash ~/nestpol.sh i1 > ~/nestpol_i1.out 2>&1; grep -a NESTPOL_DONE ~/nestpol_i1.out && touch ~/si.nest.done; fi
if [ ! -f ~/si.eval.done ]; then CK=$CKI P=i10 bash ~/evss_ae.sh && touch ~/si.eval.done; fi
pkill -f '[s]erve_batch'
$PY evsplit.py v6=v8_s5+v8_s6 mixH=h9_s5+h9_s6 mixH_noAE=h9n_s5+h9n_s6 mixI=i10_s5+i10_s6 mixI_noAE=i10n_s5+i10n_s6
$PY evsplit.py v6_s7=v8_s7+v8_s7b mixH_s7=h9_s7+h9_s7b mixH_s7_noAE=h9n_s7+h9n_s7b mixI_s7=i10_s7+i10_s7b mixI_s7_noAE=i10n_s7+i10n_s7b
$PY ~/dagi_sum.py
echo DAGI_DONE
