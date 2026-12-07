#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L() { setsid nohup bash ~/v4res_run.sh "$@" > /dev/null 2>&1 < /dev/null & sleep 40; }
for f in d4p d4cv pred none; do L train r2_$f N=256 IT=200 SEED=7 V4R_FEAT=$f; done
pgrep -fa "[i]saaclab train" | grep -oE "run_name [a-z0-9_]+" | sort -u
