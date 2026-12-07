#!/bin/bash
# dag5.sh: DAgger round on t4 - m8d (+AEGIS qp D=0) drives two-arm layouts, 5 cm coordinator teacher (+DART 0.04) takes over
# at t_sw ~ U(2,30) s; only takeover frames saved (tags dg5_i) -> convdag.sh (repos so101_coord_t4d5_w*_p*)
CK=/home/USER/v4w/openpi/checkpoints/pi05_so101_coord/m8d/11999; R=/home/USER/v4w/wx/vla_dag
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
mkdir -p $R/prev; for d in $R/dg*; do [ -d "$d" ] && mv "$d" $R/prev/; done; rm -f $R/ALLDONE
pkill -f '[s]erve_batch'; sleep 3
for g in 0 1 2 3; do rm -f ~/serve811$g.log; CUDA_VISIBLE_DEVICES=$g CFG=pi05_so101_coord bash ~/serve.sh $CK 811$g 0.35; done
for g in 0 1 2 3; do until grep -q SERVE_BATCH_READY ~/serve811$g.log 2>/dev/null; do grep -q Traceback ~/serve811$g.log 2>/dev/null && { echo SERVE_FAIL $g; exit 1; }; sleep 10; done; done
echo SERVERS_READY
for i in $(seq 0 11); do g=$((i % 4))
  CUDA_VISIBLE_DEVICES=$g WX_N=16 bash ~/recdag.sh dg5_$i 100 $((9500 + i)) V4_POLICY=127.0.0.1:811$g V4_POL_K=10 V4_DAGGER=1 V4_DG_T=2,30 \
    V4_TWO_ONLY=1 V4_AEGIS=1 V4_AEGIS_MODE=qp V4_AEGIS_D=0.0 MJ_COORD_D=0.05 V4_DART=0.04; sleep 30; done
for w in 0 1 2 3; do (setsid nohup bash ~/convdag.sh t4d5 $w > ~/convd5_$w.out 2>&1 < /dev/null &); done
echo DAG5_LAUNCHED
