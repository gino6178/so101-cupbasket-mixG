#!/bin/bash
# realgen.sh [target episodes]: teacher v9 demos in the real cell's look (colours, top camera, layout: realcam.env).
# 16 recorders x 32 envs on 4 GPUs -> raw /mnt/s1/vla_real/rs_<i>; 4 converters -> ~/v4w/lerobot/so101_coord_real2_w*_p*.
# Log ~/realgen.out. Ends with REALGEN_DONE and (unless ~/NO_SHUTDOWN) shutdown +20.
TGT=${1:-1600}; R=/mnt/s1/vla_real; H=real2
mountpoint -q /mnt/s1 || { echo NO_SSD; exit 1; }
[ -f /home/USER/real1206/realscat.env ] || { echo NO_ENV; exit 1; }
cnt() { find $R/rs_* $R/conv/${H}_* $R/done -name 'ep_*.npz' 2>/dev/null | wc -l; }
rm -f $R/ALLDONE; mkdir -p $R/conv $R/done; df -h / /mnt/s1 | tail -2
echo "START $(date -u +%T) target $TGT"; cat /home/USER/real1206/realscat.env
n0=$(cnt)
for i in $(seq 0 15); do REALENV=/home/USER/real1206/realscat.env CUDA_VISIBLE_DEVICES=$((i % 4)) WX_N=32 bash ~/recreal.sh rs_${i}_$n0 110 $((9900 + i + n0)); sleep 45; done
for w in 0 1 2 3; do (setsid nohup bash ~/convreal2.sh $H $w > ~/convreal2_$w.out 2>&1 < /dev/null &); done
echo "LAUNCHED $(date -u +%T) have $n0"; T0=$(date +%s)
while true; do sleep 300; n=$(cnt); ok=$(cat /home/USER/v4w/wx/v4rec_rs_*.log 2>/dev/null | grep -a "V4_EP " | grep -c "ok=1"); all=$(cat /home/USER/v4w/wx/v4rec_rs_*.log 2>/dev/null | grep -a -c "V4_EP ")
  echo "$(date -u +%T) saved=$n teacher_ok=$ok/$all free=$(df -h / | tail -1 | awk '{print $4}')"
  [ "$n" -ge "$TGT" ] && break; [ $(( $(date +%s) - T0 )) -gt 14400 ] && { echo TIMEOUT; break; }
  pgrep -f '[v]4go.sh v4rec rs_' > /dev/null || pgrep -f '[w]x_run' > /dev/null || { echo RECORDERS_GONE; break; }; done
pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 10
echo "COLLECT_DONE $(cnt) $(date -u +%T)"; touch $R/ALLDONE
sleep 30; until [ "$(pgrep -fc '[c]onvreal2.sh')" = 0 ]; do sleep 60; done
echo "CONV_DONE $(date -u +%T)"; grep -h FAILED ~/convreal2_*.out
ls -d /home/USER/v4w/lerobot/so101_coord_${H}_* | wc -l; du -sh --total /home/USER/v4w/lerobot/so101_coord_${H}_* | tail -1
/home/USER/v4w/openpi/.venv/bin/python - <<'PY'
import json, glob
n = f = 0
for p in sorted(glob.glob('/home/USER/v4w/lerobot/so101_coord_real2_*/meta/info.json')):
    i = json.load(open(p)); n += i['total_episodes']; f += i['total_frames']
print('PARTS_TOTAL episodes', n, 'frames', f)
PY
echo REALGEN_DONE $(date -u +%T)
[ -f ~/NO_SHUTDOWN ] || sudo shutdown -h +20
