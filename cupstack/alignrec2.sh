#!/bin/bash
# alignrec2.sh: record teacher cup-stack approaches with offset labels (wrist views + `align`).
#   NREC recorders over NGPU GPUs (defaults 8 / 4); raw episodes -> /mnt/s1/vla_align. Log ~/alignrec.out.
W=/home/USER/v4w; ENVF=/home/USER/real1206/tools/realscatD.env; OUT=/mnt/s1/vla_align
NREC=${NREC:-8}; NGPU=${NGPU:-4}
killsims() { pkill -f '[v]4go.sh'; pkill -f '[w]x_run'; pkill -f '[i]saac'; sleep 6; }
if ! mountpoint -q /mnt/s1; then
  D=$(readlink -f /dev/disk/by-id/google-local-nvme-ssd-0); [ "$(lsblk -dn -o SIZE $D | tr -d ' ')" = 375G ] || { echo BAD_DISK; exit 1; }
  [ -z "$(lsblk -n -o FSTYPE $D | tr -d ' \n')" ] || { echo DISK_NOT_BLANK; exit 1; }
  sudo mkfs.ext4 -q -F $D && sudo mkdir -p /mnt/s1 && sudo mount $D /mnt/s1 && sudo chown USER:USER /mnt/s1 || { echo MOUNT_FAIL; exit 1; }
fi
python3 /home/USER/align_patch.py $W/bimanual/oracle_cup_basket_v4.py $W/repo/sim/mj/run.py || { echo PATCH_FAIL; exit 1; }
cd /home/USER; pkill -f '[s]erve_batch'; killsims
if [ ! -s /home/USER/harness.env ]; then   # the harness' own environment: the layout RNG depends on it
  rm -rf $W/wx/v4rec_envp $W/wx/v4rec_envp.log
  REALENV=$ENVF RR=/home/USER/v4w/wx/vla_ev CUDA_VISIBLE_DEVICES=0 WX_N=2 bash ~/recreal.sh envp 100000 7100 V4_REC=0 V4_EPISODES=2 > /dev/null
  for i in $(seq 1 60); do P_=$(pgrep -f '[i]saaclab play' | head -1); [ -n "$P_" ] && break; sleep 2; done; sleep 3
  cat /proc/$P_/environ | tr '\000' '\n' | grep -E '^(MJ_|BITIDY_|WX_|V4_|SEED=)' | grep -v -E '^(V4_POLICY|V4_POL_|V4_REC|V4_EPISODES|WX_N|WX_VLA_DIR|V4_OUT)' > /home/USER/harness.env
  killsims; echo "HARNESS_ENV $(wc -l < /home/USER/harness.env)"
fi
E=$(cat /home/USER/harness.env | tr '\n' ' ' | sed 's/SEED=7100/SEED=7300/g')
env $E MJ_PRESORT_P=0.5 SIMDIR=$W/repo/sim $W/IsaacLabTutorial/.venv/bin/python /home/USER/catlist3.py 7300 12000 > /home/USER/cat7300.json 2> /home/USER/cat7300.err
python3 -c "import json; d=json.load(open('/home/USER/cat7300.json')); print('SCAN', {k: len(v) for k, v in d.items() if isinstance(v, list)})" || { tail -3 /home/USER/cat7300.err; echo SCAN_FAIL; exit 1; }
mkdir -p $OUT
TL="V4_LAG=0.12,0.24 V4_LAG_D=0,1 V4_SPEED=0.6 V4_EP_T=90"
for i in $(seq 0 $((NREC - 1))); do
  LS=$(python3 -c "
import json; d=json.load(open('/home/USER/cat7300.json')); a=d.get('cup_on_presorted_1task', []) + d.get('cupcup_2arm', []) + d.get('cup_on_presorted_2arm', []); print(','.join(map(str, a[$i::$NREC])))")
  HV=0.008; [ $((i % 2)) = 1 ] && HV=0.022
  REALENV=$ENVF RR=$OUT CUDA_VISIBLE_DEVICES=$((i % NGPU)) WX_N=24 bash ~/recreal.sh al_$i 100000 7300 V4_EP_LIST=$LS V4_ALIGN_REC=1 MJ_AIM_E0=0.02 MJ_TRIM_TMAX=5 MJ_TRIM_HOVER=$HV MJ_PRESORT_P=0.5 $TL; sleep 35; done
echo "ALIGNREC_LAUNCHED $(date -u +%T)"
T0=$(date +%s); until [ "$(grep -al WX_EXIT $W/wx/v4rec_al_?.log 2>/dev/null | wc -l)" = $NREC ]; do sleep 60; echo "$(date -u +%T) saved $(find $OUT -name 'ep_*.npz' | wc -l)"; [ $(( $(date +%s) - T0 )) -gt ${TMAX:-2400} ] && break; done
killsims
echo "ALIGNREC_DONE $(date -u +%T) saved $(find $OUT -name 'ep_*.npz' | wc -l) $(du -sh $OUT | cut -f1)"
