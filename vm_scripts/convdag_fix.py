"""convdag_fix.py: make ~/convdag.sh restart-safe (12/3). After a preemption the part counter restarted at 0 and collided
with repos converted before it. Now: a batch dir left over from an interrupted conversion is re-converted (its half-written
repo is removed first), and the counter starts at the first index that has neither a repo nor a failed dir."""
import os
p = os.path.expanduser("~/convdag.sh"); s = open(p).read()
if "nvcomp-restart-safe" in s: raise SystemExit("already")
a = "k=0\nwhile true; do\n  d=$R/conv/${H}_w${W}_p$k\n"
b = """# nvcomp-restart-safe
free_k() { k=0; while [ -e $HF_LEROBOT_HOME/so101_coord_${H}_w${W}_p$k ] || [ -e $R/conv/failed_${H}_w${W}_p$k ] || [ -e $R/done/${H}_w${W}_p$k ]; do k=$((k + 1)); done; }
for d in $(ls -d $R/conv/${H}_w${W}_p* 2>/dev/null); do
  n=${d##*_p}; rm -rf $HF_LEROBOT_HOME/so101_coord_${H}_w${W}_p$n; echo "[$(date -u +%T)] leftover part $n: $(ls $d | wc -l)"
  if nice -n 5 .venv/bin/python /home/USER/v4w/repo/sim/vla/convert_to_lerobot.py ${CONV_EXTRA:-} --src $d --repo so101_coord_${H}_w${W}_p$n > $R/conv/log_${H}_w${W}_p$n.txt 2>&1; then mv $d $R/done/; echo "  ok leftover"; else echo "  FAILED part $n"; mv $d $R/conv/failed_${H}_w${W}_p$n; fi
done
free_k
while true; do
  d=$R/conv/${H}_w${W}_p$k
"""
assert s.count(a) == 1; s = s.replace(a, b)
a2 = "  k=$((k + 1))\ndone"; assert s.count(a2) == 1; s = s.replace(a2, "  free_k\ndone")
open(p + ".bak_1203", "w").write(open(p).read()); open(p, "w").write(s); print("CONVDAG_FIXED")
