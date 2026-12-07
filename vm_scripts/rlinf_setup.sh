#!/bin/bash
# rlinf_setup.sh: official RLinf (github.com/RLinf/RLinf) at the commit used on p1 on 11/26, openpi model support,
# lightest env extra (metaworld; our Isaac sim runs in its own venv and talks to RLinf over TCP).
export PATH=/home/USER/.local/bin:$PATH
mkdir -p ~/ext && cd ~/ext
[ -d RLinf ] || git clone https://github.com/RLinf/RLinf.git
cd RLinf && git checkout -q ed0e1b836d11ec50eef4e5133e6b42ebd370cab9 && git log -1 --format="%H %ad"
[ -x .venv/bin/python ] && .venv/bin/python -c "import torch, rlinf" 2>/dev/null && { echo RLINF_ALREADY; exit 0; }
bash requirements/install.sh embodied --model openpi --env metaworld > ~/rlinf_install.log 2>&1
.venv/bin/python -c "import torch, sys; print(sys.version.split()[0], torch.__version__, torch.cuda.device_count())" && echo RLINF_INSTALL_OK || { echo RLINF_INSTALL_FAIL; tail -20 ~/rlinf_install.log; }
