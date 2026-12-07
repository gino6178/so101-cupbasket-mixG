#!/bin/bash
# redag.sh: redo the DAgger part-3 conversion broken by the disk-full moment (nvcomp 11/27)
pkill -f '[c]onvert_to_lerobot'; pkill -f '[c]onvdag.sh'; sleep 5
R=/home/USER/v4w/wx/vla_dag; rm -rf /home/USER/v4w/lerobot/so101_coord_t4d5_w*_p3
for w in 0 1 2 3; do mv $R/conv/t4d5_w${w}_p3/*.npz $R/dg5_0/ && rmdir $R/conv/t4d5_w${w}_p3; done
echo "raw left $(ls $R/dg5_*/*.npz | wc -l)"; touch $R/ALLDONE
for w in 0 1 2 3; do (setsid nohup bash /home/USER/convdag.sh t4d5b $w > /home/USER/convd5b_$w.out 2>&1 < /dev/null &); done
sleep 2; echo "workers $(pgrep -fc '[c]onvdag')"; df -h / | tail -1
for d in /home/USER/v4w/lerobot/so101_coord_t4d5_*; do python3 -c "import json;print(json.load(open('$d/meta/info.json'))['total_episodes'])"; done | paste -sd+ | bc
