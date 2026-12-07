#!/bin/bash
# sla_dl.sh: anonymous download of the public SLA weights (the stored HF login on this VM has expired)
cd /mnt/s1/Spatial-Forcing/SLA
export HF_HOME=/mnt/s1/hf_anon HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TMPDIR=/mnt/s1/tmp
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p checkpoints $HF_HOME
for r in haofuly/SLA_base haofuly/SLA_training_component; do
  .venv/bin/hf download $r --repo-type model --local-dir checkpoints/ 2>&1 | tail -4
  echo "DL_DONE $r $(date -u +%T)"
done
du -sh checkpoints/*; find checkpoints -maxdepth 3 -not -path '*/.cache/*' | head -50; df -h /mnt/s1 | tail -1
echo SLA_DL_END
