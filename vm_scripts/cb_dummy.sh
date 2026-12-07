#!/bin/bash
# cb_dummy.sh: fresh 1-iteration placeholder checkpoint for BiTidy-CupBasket-SO101 (run name dummy); prints its path
export PATH=$HOME/.local/bin:$PATH
cd ~/IsaacLabTutorial
cp ~/bimanual/*.py src/isaaclab_tutorial/tasks/bimanual/
find logs -path "*bitidy_cup_basket/*dummy*" -name 'model_*.pt' -delete
uv run isaaclab train --rl_library rsl_rl --task BiTidy-CupBasket-SO101 --num_envs 64 --seed 1 --run_name dummy --max_iterations 1 presets=newton_mjwarp > ~/dummy_CupBasket.log 2>&1
CK=$(find logs -name 'model_*.pt' -path "*bitidy_cup_basket/*dummy*" | sort -V | tail -1)
echo "CK=$HOME/IsaacLabTutorial/$CK"; [ -z "$CK" ] && grep -aA14 Traceback ~/dummy_CupBasket.log | tail -16
grep -a -i "obs.*shape\|observation.*dim\|num_obs\|Observation Manager" -A12 ~/dummy_CupBasket.log | grep -a "Shape\|shape\|policy\|critic" | head -12
