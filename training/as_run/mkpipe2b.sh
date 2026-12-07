#!/bin/bash
# mkpipe2b.sh: build ~/pipe2b.sh = pipe2.sh helpers + stages 4-5 only, with the HF arrow cache on the local SSD
S=/home/USER/real1206/tools/pipe2.sh; O=/home/USER/pipe2b.sh
a=$(grep -n 'echo "SERVERS_READY' $S | head -1 | cut -d: -f1)
b=$(grep -n '^# ---- 4\.' $S | head -1 | cut -d: -f1)
head -n $a $S > $O
cat >> $O <<'EOT'
echo "RESTART $(date -u +%T) (stages 4-5 only)"; mountpoint -q /mnt/s1 || fin NO_SSD
echo "restart cause: boot disk full while building the dataset cache"
echo "restart fix: HF_DATASETS_CACHE on /mnt/s1, old caches removed, keep/sfA moved to /mnt/s1"
echo "restart free: $(df -h / | tail -1 | awk '{print $4}') boot, $(df -h /mnt/s1 | tail -1 | awk '{print $4}') ssd"
sudo shutdown -c 2>/dev/null; rm -f /home/USER/NO_SHUTDOWN
mkdir -p /mnt/s1/ck /mnt/s1/tmp /mnt/s1/hfcache
cd $W/openpi; export HOME=$W TMPDIR=/mnt/s1/tmp HF_LEROBOT_HOME=/mnt/s1/lerobot HF_DATASETS_CACHE=/mnt/s1/hfcache
EOT
tail -n +$b $S >> $O
bash -n $O && echo SYNTAX_OK $(wc -l < $O)
