#!/bin/bash
# task_residual_mn.sh <node_rank> <nnodes> <master_ip> <stamp> <bcrnn.pt> <tag> <iterations> [extra hydra]:
# multi-node (one GPU per VM) residual PPO on BiTidy-$TASK-SO101 (default CupBasket): frozen BC-RNN + residual, gripper
# masked, sparse reward (zero the task's per-step shaping terms via the extra hydra args), gamma 0.998, NaN guard.
# Every node runs N envs; rank 0 writes the checkpoints. Optional: RESUME=<model.pt>, BITIDY_DS_SNAPS (DemoStart). Log: ~/resmn_<tag>.log
export PATH=$HOME/.local/bin:$PATH BITIDY_RES_SCALE=${BITIDY_RES_SCALE:-0.5}
R=$1; NN=$2; M=$3; ST=$4; export BITIDY_BCRNN=$5; TAG=$6; IT=$7; shift 7
cd ~/IsaacLabTutorial; cp ~/bimanual/*.py src/isaaclab_tutorial/tasks/bimanual/
uv run isaaclab train_multigpu --nproc_per_node 1 --nnodes $NN --node_rank $R --master_addr $M --master_port ${PORT:-29513} \
  --rl_library rsl_rl --task BiTidy-${TASK:-CupBasket}-SO101 --num_envs ${N:-16384} --seed ${SEED:-7} --run_name $TAG --max_iterations $IT \
  --run_timestamp $ST ${RESUME:+--checkpoint $RESUME} --external_callback isaaclab_tutorial.tasks.bimanual.nanguard.install_residual_guarded \
  presets=newton_mjwarp agent.algorithm.gamma=0.998 agent.algorithm.learning_rate=${LR:-1e-4} agent.algorithm.desired_kl=0.005 \
  agent.actor.distribution_cfg.init_std=0.1 "$@" > ~/resmn_$TAG.log 2>&1
echo "TRAIN_EXIT=$?" >> ~/resmn_$TAG.log
