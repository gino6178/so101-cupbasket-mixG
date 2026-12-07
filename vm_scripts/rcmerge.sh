#!/bin/bash
# rcmerge.sh: merge the rollout parts so101_rc_w*_p* into so101_rc (all but 2 parts) and so101_rc_eval (2 held-out parts);
# videos hard-linked, parquet columns (incl. is_success) kept by merge_lerobot.py.
R=/home/USER/v4w/lerobot_rc; cd $R
rm -rf mg_tr mg_ev so101_rc so101_rc_eval; mkdir mg_tr mg_ev; k=0; j=0
for p in $(ls -d so101_rc_w*_p* | sort -V); do
  case $p in so101_rc_w3_p0|so101_rc_w12_p0) ln -s $R/$p mg_ev/rc_p$j; j=$((j+1));; *) ln -s $R/$p mg_tr/rc_p$k; k=$((k+1));; esac; done
echo "train parts $k eval parts $j"
PY=/home/USER/v4w/openpi/.venv/bin/python; M=/home/USER/v4w/repo/sim/vla/merge_lerobot.py
$PY $M --root $R/mg_tr --parts 'rc_p*' --out so101_rc --link 2>&1 | tail -1; mv mg_tr/so101_rc $R/so101_rc
$PY $M --root $R/mg_ev --parts 'rc_p*' --out so101_rc_eval --link 2>&1 | tail -1; mv mg_ev/so101_rc_eval $R/so101_rc_eval
for d in so101_rc so101_rc_eval; do $PY - <<PYEOF
import pyarrow.parquet as pq, glob, json
fs=sorted(glob.glob("$R/$d/data/*/*.parquet")); ok=sum(bool(pq.read_table(f,columns=["is_success"]).column(0)[0].as_py()) for f in fs)
t=pq.read_table(fs[0]); print("$d", len(fs), "eps ok", ok, t.schema.field("is_success"), json.load(open("$R/$d/meta/info.json"))["total_frames"])
PYEOF
done
echo RCMERGE_DONE
