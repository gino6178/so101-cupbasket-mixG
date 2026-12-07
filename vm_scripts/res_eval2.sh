#!/bin/bash
# res_eval2.sh <residual model.pt> <tag> <n_envs> <video 0|1> [KEY=VAL ...]: BC-RNN + residual eval on CupBasket with
# extra env vars (geometry / BITIDY_RETREAT / BITIDY_CB_DIAG=1). Log ~/reseval_<tag>.log; video ~/reseval_<tag>.mp4
export PATH=$HOME/.local/bin:$PATH BITIDY_BCRNN=${BITIDY_BCRNN:-$HOME/bcx_e1A_r3.pt} BITIDY_RESIDUAL=$1
TAG=$2; N=$3; VID=$4; shift 4
for kv in "$@"; do export "$kv"; done
cd ~/IsaacLabTutorial; cp ~/bimanual/*.py src/isaaclab_tutorial/tasks/bimanual/
CK=$(find logs -name 'model_*.pt' -path "*bitidy_cup_basket/*dummy*" | sort -V | tail -1)
export BITIDY_SCRIPT=${BITIDY_SCRIPT:-residual:ResidualScript}
if [ "$VID" = 1 ]; then
  BITIDY_VIDEO=~/reseval_$TAG.mp4 BITIDY_RENDER_STEPS=${BITIDY_RENDER_STEPS:-1800} BITIDY_EYE=0.16,-0.55,0.40 BITIDY_LOOK=0.16,0,0.05 uv run isaaclab play --rl_library rsl_rl --task BiTidy-CupBasket-SO101-Render --num_envs 4 --seed ${SEED:-9} --checkpoint "$CK" --visualizer none --external_callback isaaclab_tutorial.tasks.bimanual.scripted.install_scripted presets=newton_mjwarp,newton_renderer > ~/reseval_${TAG}_vid.log 2>&1
else
  uv run isaaclab play --rl_library rsl_rl --task BiTidy-CupBasket-SO101 --num_envs $N --seed ${SEED:-5} --checkpoint "$CK" --visualizer none --external_callback isaaclab_tutorial.tasks.bimanual.scripted.install_scripted presets=newton_mjwarp > ~/reseval_$TAG.log 2>&1
fi
echo RESEVAL_DONE >> ~/reseval_$TAG.log
