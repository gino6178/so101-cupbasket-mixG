#!/bin/bash
# sla_setup.sh: SLA (github.com/OpenHelix-Team/Spatial-Forcing, folder SLA) workspace on the local SSD /mnt/s1 (ephemeral:
# gone after a stop / preemption -> rerun this script). Checkpoints of our runs go to the boot disk instead.
set -x
if ! mountpoint -q /mnt/s1; then
  sudo mkdir -p /mnt/s1
  sudo blkid /dev/nvme1n1 | grep -q ext4 || sudo mkfs.ext4 -q -F /dev/nvme1n1
  sudo mount /dev/nvme1n1 /mnt/s1 && sudo chown USER:USER /mnt/s1
fi
df -h /mnt/s1 | tail -1
cd /mnt/s1
[ -d Spatial-Forcing ] || git clone -q https://github.com/OpenHelix-Team/Spatial-Forcing.git
cd Spatial-Forcing && git log -1 --format='%H %ad' && cd SLA
export PATH=/home/USER/.local/bin:$PATH UV_CACHE_DIR=/mnt/s1/uvcache TMPDIR=/mnt/s1/tmp HF_HOME=/home/USER/.cache/huggingface
mkdir -p /mnt/s1/tmp
GIT_LFS_SKIP_SMUDGE=1 uv sync 2>&1 | tail -5
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . 2>&1 | tail -2
echo UV_DONE $(date -u +%T)
mkdir -p checkpoints
.venv/bin/hf download haofuly/SLA_base --repo-type model --local-dir checkpoints/ 2>&1 | tail -3 || .venv/bin/huggingface-cli download haofuly/SLA_base --repo-type model --local-dir checkpoints/ 2>&1 | tail -3
echo BASE_DONE $(date -u +%T)
.venv/bin/hf download haofuly/SLA_training_component --repo-type model --local-dir checkpoints/ 2>&1 | tail -3 || .venv/bin/huggingface-cli download haofuly/SLA_training_component --repo-type model --local-dir checkpoints/ 2>&1 | tail -3
echo COMP_DONE $(date -u +%T)
du -sh checkpoints/* .venv; find checkpoints -maxdepth 2 | head -40; df -h /mnt/s1 / | tail -2
echo SLA_SETUP_END
