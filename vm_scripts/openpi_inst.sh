#!/bin/bash
# openpi at the colleague's commit 215abfb in ~/v4w/openpi (+ SO-101 slide config), for serve_batch.py
set -e
export PATH=$HOME/.local/bin:$PATH
cd ~/v4w
[ -d openpi ] || git clone -q --recurse-submodules https://github.com/Physical-Intelligence/openpi.git
cd openpi && git checkout -q 215abfb && git submodule update -q --init --recursive
GIT_LFS_SKIP_SMUDGE=1 uv sync 2>&1 | tail -3
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e . 2>&1 | tail -1
C=src/openpi/training/config.py
[ -f $C.orig ] || cp $C $C.orig
wc -l $C.orig
cp $C.orig $C; tail -n +1 ~/v4w/repo/sim/vla/openpi/config_append.py >> $C
cp ~/v4w/repo/sim/vla/openpi/so101_policy.py src/openpi/policies/so101_policy.py
uv run python -c "
from openpi.training import config as C
c = C.get_config('pi05_so101_cupbasket_slide'); print('CFG', c.name, c.data.repo_id, c.data.slide, c.model.action_dim, c.model.action_horizon)"
echo OPENPI_OK
