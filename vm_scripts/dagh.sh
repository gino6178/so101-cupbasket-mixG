#!/bin/bash
# dagh.sh (11/30): DAgger round with the closed-loop nesting teacher (MJ_TRIM_TOL=0.002, run.py v9) on the FIXED sim
# (BITIDY_CB_SUBSTEPS=8). Student mixG (+AEGIS qp D0) takes over at U(2,30) s as before. 12 recorders x <= 100 demos:
# 6 on two-cups-same-basket scenes only (V4_EP_LIST, seeds 9100-9105), 6 regular (4 of them two-arm-only) -> t4s9.
# Merge mixG's parts + t4s9 -> so101_mixH; fine-tune from mixG 6000 steps (mixG's recipe); eval on the fixed sim with
# AEGIS (P=h9) and without (P=h9n). Stage markers ~/sh.{collect,conv,train,eval,evaln}.done let a relaunch after spot
# preemption resume.
R=/home/USER/v4w/wx/vla_dag; OP=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord; PY=~/v4w/openpi/.venv/bin/python
K=/home/USER/v4w/keep/mixG/5999; SS="BITIDY_CB_SUBSTEPS=8"; TR="MJ_TRIM_TOL=0.002"
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
NEST[0]=0,2,10,18,41,69,83,87,102,125,189,224,282,296,313,344,356,366,416,443,499,505,514,523,573,593,638,650,672,697,708,735,739,768,782,826,863,913,949,998,1001,1074,1084,1147,1224,1229,1245,1338,1351,1355,1371,1378,1397,1420,1459,1464,1536,1537,1544,1545,1551,1579,1582,1599,1603,1615,1725,1726,1732,1770,1788,1819,1824,1827,1832,1865,1880,1893,1924,1941,1947,2001,2062,2083,2090,2113,2125,2152,2153,2173,2188,2208,2209,2250,2264,2299,2346,2403,2422,2435,2458,2475,2497,2552,2560,2563,2623,2641,2651,2689,2767,2772,2792,2843,2855,2874,2947,2949,2964,3039,3054,3093,3117,3122,3141,3177,3209,3248,3308,3337,3358,3364,3371,3373,3385,3413,3428,3442,3460,3471,3473,3523,3535,3582,3591,3630,3640,3692,3722,3768,3845,3909,4052,4059,4061,4071,4086,4096,4142,4149,4173,4217,4229,4241,4306,4328,4346,4390,4398,4402,4419,4436,4451,4490,4497
NEST[1]=5,7,30,81,113,125,142,154,188,207,240,259,271,361,382,411,432,435,449,475,481,540,581,625,698,719,721,728,733,759,764,787,790,816,853,870,878,893,897,946,1043,1076,1105,1109,1144,1145,1234,1279,1327,1329,1330,1359,1391,1430,1477,1482,1566,1585,1604,1611,1612,1736,1781,1802,1826,1847,1861,1922,1923,1937,1957,1975,1990,2032,2037,2058,2060,2066,2073,2084,2088,2142,2291,2304,2374,2515,2562,2601,2622,2624,2650,2656,2688,2710,2741,2753,2816,2867,2894,2921,2940,2941,2971,2972,2991,3025,3060,3072,3093,3097,3133,3142,3153,3160,3188,3190,3225,3270,3276,3280,3290,3301,3314,3342,3401,3422,3451,3475,3497,3513,3522,3555,3639,3662,3680,3686,3709,3750,3780,3801,3843,3876,3902,3925,3975,3989,4084,4091,4098,4125,4157,4172,4182,4183,4199,4205,4252,4259,4314,4327,4328,4378,4386,4463
NEST[2]=55,84,87,118,123,124,134,168,226,253,275,278,293,303,315,320,328,341,389,405,426,427,477,500,503,562,591,614,625,641,732,738,743,761,772,820,830,891,904,912,950,984,1025,1053,1058,1059,1100,1145,1218,1271,1277,1288,1309,1316,1332,1374,1377,1418,1469,1473,1484,1534,1545,1564,1566,1614,1642,1647,1658,1669,1688,1692,1776,1782,1835,1844,1885,1904,1928,1975,1983,1989,2019,2020,2068,2094,2095,2104,2105,2164,2166,2179,2213,2231,2250,2252,2262,2290,2316,2330,2334,2365,2402,2419,2424,2456,2457,2477,2539,2624,2627,2650,2692,2741,2805,2839,2879,2897,2899,2968,2981,3041,3044,3053,3087,3094,3108,3110,3146,3184,3224,3263,3303,3315,3392,3416,3504,3516,3557,3577,3587,3630,3642,3645,3737,3800,3827,3865,3874,3962,3972,3974,3986,3996,4017,4044,4074,4102,4134,4136,4146,4207,4220,4243,4264,4270,4277,4297,4305,4361,4382,4397,4411,4414,4418,4422,4453,4459,4466
NEST[3]=6,23,40,108,132,169,217,253,294,361,374,402,418,452,453,475,485,491,501,568,571,572,669,686,701,709,722,724,743,752,756,777,820,826,841,874,875,920,974,982,998,1045,1050,1089,1101,1110,1138,1151,1190,1204,1239,1256,1340,1376,1383,1393,1483,1504,1507,1515,1572,1576,1582,1591,1617,1653,1692,1716,1739,1744,1745,1779,1782,1849,1851,1905,1917,1959,1990,2008,2012,2092,2096,2229,2234,2235,2305,2327,2337,2339,2344,2354,2368,2484,2487,2507,2533,2543,2600,2616,2624,2647,2663,2677,2691,2706,2773,2776,2812,2820,2862,2926,2937,2975,3006,3014,3042,3061,3087,3100,3108,3147,3169,3176,3196,3213,3226,3228,3288,3301,3313,3332,3342,3414,3428,3444,3451,3482,3493,3527,3583,3596,3615,3661,3697,3740,3748,3784,3805,3895,3928,3982,4002,4015,4036,4115,4233,4237,4240,4245,4280,4302,4383,4413,4419,4429,4435,4456,4476,4491
NEST[4]=85,89,97,124,144,217,274,360,374,409,422,424,431,469,488,504,578,602,657,672,676,695,703,748,751,787,799,849,884,894,908,913,937,946,950,954,995,1000,1008,1014,1041,1042,1050,1067,1081,1094,1099,1101,1132,1172,1185,1186,1211,1219,1235,1255,1276,1389,1406,1420,1426,1431,1436,1476,1481,1525,1526,1623,1627,1635,1678,1717,1752,1817,1826,1832,1914,1923,1931,2026,2079,2086,2120,2164,2174,2220,2226,2244,2268,2301,2304,2335,2342,2353,2376,2419,2431,2472,2567,2574,2575,2590,2609,2623,2657,2662,2672,2683,2755,2801,2804,2859,2860,2863,2889,2892,2944,2948,2969,2970,2975,2986,2987,3025,3033,3085,3163,3176,3191,3198,3226,3288,3327,3372,3389,3407,3471,3504,3529,3534,3562,3570,3594,3606,3643,3666,3669,3683,3833,3842,3862,3875,3915,3946,3993,4052,4057,4101,4111,4127,4143,4163,4290,4316,4350,4363,4377,4381,4400,4495,4499
NEST[5]=8,14,56,60,74,82,104,122,147,158,301,306,312,362,509,528,569,578,587,590,660,664,681,689,724,727,857,869,890,913,928,929,941,942,976,1051,1064,1081,1100,1107,1154,1156,1170,1171,1174,1178,1182,1197,1212,1236,1254,1261,1349,1357,1421,1429,1452,1483,1520,1553,1556,1596,1623,1627,1726,1793,1797,1812,1819,1820,1827,1829,1842,1846,1861,1930,1944,1947,1965,1975,1981,1989,1995,2085,2104,2110,2118,2211,2263,2303,2310,2337,2345,2355,2360,2367,2450,2474,2475,2535,2549,2568,2575,2600,2605,2611,2632,2655,2662,2664,2720,2734,2748,2772,2775,2779,2792,2836,2855,2869,2879,2893,2920,2924,2968,2994,3000,3027,3066,3072,3105,3120,3128,3176,3201,3223,3257,3281,3289,3302,3360,3391,3411,3413,3425,3448,3452,3517,3528,3538,3539,3559,3588,3615,3625,3680,3691,3701,3761,3808,3827,3836,3849,3854,3863,3888,3906,3912,3921,3928,3942,3956,3980,3987,4017,4081,4105,4110,4112,4116,4137,4145,4147,4152,4184,4224,4235,4242,4255,4261,4289,4362,4364,4386,4418,4448
cnt() { find $R/dgh_* $R/conv/t4s9* $R/done -name 'ep_*.npz' 2>/dev/null | wc -l; }
grep -q TRIM_TG_MAX /home/USER/v4w/repo/sim/mj/run.py || { echo NO_TRIM_PATCH; exit 1; }
if [ ! -f ~/sh.collect.done ]; then
  [ -d $K/params ] || { echo NO_MIXG; exit 1; }
  if [ "$(cnt)" = 0 ]; then  # first launch: room for this round (both are copies: params in keep/mixG, dataset re-mergeable)
    rm -rf $OP/mixG /home/USER/v4w/lerobot/so101_mixG /home/USER/v4w/lerobot/so101_mixB; mkdir -p $R/prev; for d in $R/dgs8_*; do [ -d "$d" ] && mv "$d" $R/prev/; done
  fi
  rm -f $R/ALLDONE; df -h / | tail -1
  pkill -f '[s]erve_batch'; sleep 3
  for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $K 811$g 0.35; done
  for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
  echo SERVERS_READY $(date -u +%T)
  AE="V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 $SS $TR"
  n0=$(cnt); left=$(( (1050 - n0) / 12 + 1 )); [ $left -gt 100 ] && left=100
  rec() { i=$1; g=$((i % 4)); EX=""
    if [ $i -lt 6 ]; then L=${NEST[$i]}; [ $n0 -gt 0 ] && L=$(echo $L | tr ',' '\n' | tac | paste -sd,); EX="V4_EP_LIST=$L"; sd=$((9100 + i))
    else sd=$((9106 + i + n0)); [ $((i % 3)) -ne 2 ] && EX="V4_TWO_ONLY=1"; fi
    CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dgh_${i}_$n0 $left $sd V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 $EX $AE; }
  for i in $(seq 0 11); do rec $i; sleep 30; done
  for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s9 $w > ~/convs9_$w.out 2>&1 < /dev/null &); done
  echo COLLECT_LAUNCHED $(date -u +%T) have $n0
  T0=$(date +%s)
  while true; do sleep 600; n=$(cnt); echo "$(date -u +%T) saves=$n"
    [ "$n" -ge 1050 ] && break; [ $(( $(date +%s) - T0 )) -gt 9000 ] && break
    pgrep -f '[v]4go.sh v4rec dgh_' > /dev/null || pgrep -f '[w]x_run' > /dev/null || break; done
  bash ~/stop6.sh; echo "COLLECT_DONE $(cnt)"; touch ~/sh.collect.done
fi
if [ ! -f ~/sh.conv.done ]; then
  touch $R/ALLDONE
  pgrep -fc '[c]onvdag' > /dev/null || for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4s9 $w > ~/convs9_$w.out 2>&1 < /dev/null &); done
  sleep 30; until [ "$(pgrep -fc '[c]onvdag')" = 0 ]; do sleep 60; done; echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convs9_*.out
  rm -rf $R/done
  bash ~/mixmerge.sh so101_mixH "/home/USER/v4w/lerobot_mix_so101_mixB:mix_p*" "/home/USER/v4w/lerobot:so101_coord_t4d6_*" "/home/USER/v4w/lerobot:so101_coord_t4s8_*" "/home/USER/v4w/lerobot:so101_coord_t4s9_*" || { echo MERGE_FAIL; exit 1; }
  python3 -c "import json;i=json.load(open('/home/USER/v4w/lerobot/so101_mixH/meta/info.json'));print('MERGED',i['total_episodes'],i['total_frames'])" || exit 1
  touch ~/sh.conv.done; df -h / | tail -1
fi
if [ ! -f ~/sh.train.done ]; then
  export NV_BASE_CK=$K NV_ASSET=so101_cupbasket_v6
  if [ -d $OP/mixH ] && ls $OP/mixH | grep -qE '^[0-9]+$'; then ( cd /home/USER/v4w/openpi; export HOME=/home/USER/v4w TMPDIR=/home/USER/v4w/tmp HF_LEROBOT_HOME=/home/USER/v4w/lerobot WANDB_MODE=offline XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 PYTHONUNBUFFERED=1 NV_REPO=so101_mixH NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64
      rm -rf $OP/mixH/*.orbax-checkpoint-tmp-*; mv /home/USER/train_mixH.log /home/USER/train_mixH_prev.log
      setsid nohup .venv/bin/python scripts/train.py pi05_so101_coord --exp-name=mixH --resume > /home/USER/train_mixH.log 2>&1 < /dev/null & ); echo TRAIN_RESUMED
  else bash ~/train.sh mixH NV_REPO=so101_mixH NV_STEPS=6000 NV_LR=2e-5 NV_BATCH=128 NV_FSDP=1 NV_WORKERS=64; fi
  sleep 120; until ! pgrep -f '[s]cripts/train.py' > /dev/null; do sleep 120; done
  grep -a Traceback ~/train_mixH.log && { echo TRAIN_FAIL; exit 1; }
  C=$OP/mixH/5999; [ -d $C/params ] || { echo NO_CKPT; exit 1; }
  mkdir -p /home/USER/v4w/keep/mixH/5999 && cp -r $C/params $C/assets /home/USER/v4w/keep/mixH/5999/ && touch ~/sh.train.done
  echo "TRAIN_DONE $(date -u +%T)"
fi
export HOME=/home/USER NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999; cd ~
if [ ! -f ~/sh.eval.done ]; then CK=/home/USER/v4w/keep/mixH/5999 P=h9 bash ~/evss_ae.sh && touch ~/sh.eval.done; fi
if [ ! -f ~/sh.evaln.done ]; then CK=/home/USER/v4w/keep/mixH/5999 P=h9n bash ~/evss_na.sh && touch ~/sh.evaln.done; fi
pkill -f '[s]erve_batch'
$PY evsplit.py v6=v8_s5+v8_s6 mixG=g8_s5+g8_s6 mixH=h9_s5+h9_s6 mixG_noAE=g8n_s5+g8n_s6 mixH_noAE=h9n_s5+h9n_s6
$PY evsplit.py v6_s7=v8_s7+v8_s7b mixG_s7=g8_s7+g8_s7b mixH_s7=h9_s7+h9_s7b mixG_s7_noAE=g8n_s7+g8n_s7b mixH_s7_noAE=h9n_s7+h9n_s7b
python3 -c "
import json
for p in ('v8','g8','h9','g8n','h9n'):
    E=[json.loads(l) for t in ('s5','s6','s7','s7b') for l in open(f'/home/USER/v4w/wx/v4rec_{p}_{t}/episodes.jsonl')]
    print(p,'n',len(E),'succ',round(sum(e['ok'] for e in E)/len(E),3),'eject_eps',sum(e.get('ej',[0])[0]>0 for e in E))"
echo DAGH_DONE
