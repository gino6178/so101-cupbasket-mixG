#!/bin/bash
# v4res_run.sh <train|play> <tag> [KEY=VAL ...]: residual PPO on the V4 oracle (token off) in the V4 scene.
# Same scene env as the colleague's wx_run.sh v4rec (D435 stand, Fin-Ray PRB, slide, cb3_geo.env), cameras off.
# HOME = ~/v4w (isolated copy of IsaacLabTutorial). Log ~/v4w/wx/v4res_<mode>_<tag>.log
W=/home/USER/v4w
MODE=$1; TAG=$2; shift 2
mkdir -p $W/tmp $W/wx
export TMPDIR=$W/tmp HOME=$W PATH=/home/USER/.local/bin:$PATH UV_NO_SYNC=1 UV_CACHE_DIR=/home/USER/.cache/uv
set -a; . $W/cb3_geo.env; set +a
R4=$W/repo
export V4_REPO=$R4 MJ_SO101=$W/carry/ext/sim2real/assets/so101/so101_new_calib.xml MJ_FINRAY_DIR=$W/carry/assets/finray \
  WX_FINRAY_DIR=$R4/cad/finray/usd WX_FINRAY_PRB_DIR=$R4/cad/finray/prb \
  V4_REC=0 WX_CAMS=0 WX_REAL=0 V4_OUT=$W/wx/v4res_$TAG \
  BITIDY_CB_SLIDE=1 BITIDY_CB_SLIDE_JOINT=1 BITIDY_CB_SLIDE_NOISE=0 \
  BITIDY_CB_LEFT_X=-0.09024 BITIDY_CB_FACING_X=0.43024 BITIDY_CB_IN_L=0.18 BITIDY_CB_IN_W=0.12 \
  BITIDY_CB_BASE_JITTER=0 BITIDY_CB_BASE_YAW=0 BITIDY_CB_BASE_BACK=0 BITIDY_CB_BASE_SIDE=0 \
  BITIDY_CB_EPISODE_S=100000 BITIDY_NO_SUCCESS_END=1 WX_ARM_ACTION_SCALE=1.0 BITIDY_CB_OPEN_DEG=22.92 \
  BITIDY_DESK_XY=1.2,1.3 WX_SLIDE_DIR=$R4/cad/slide/usd WX_GRIPPER=finray WX_FINRAY_PRB=1 WX_DISTRACTORS=0 \
  MJ_FINRAY=prb MJ_RAND_BASE=0 MJ_RAND_PHYS=1 WX_TOP_POSE=D435 BITIDY_CB_PALETTE=paint9 \
  BITIDY_CB_PHYS=gains,joints,mass,mat WX_ENV_SPACING=6 MJ_TOKEN=0 BITIDY_CB_RACK=0 \
  V4R_FEAT=pred   PYTHONPATH=$W/flowcoll_pkg FLOW_PRIOR=$W/flowcoll_pkg/prior_B.pt FLOW_EYE=0.17,-0.79,0.797 FLOW_LOOK=0.17,0.01,0.032   FLOW_CAM_W=640 FLOW_CAM_H=360 FLOW_CAM_FOCAL=15.2449 FLOW_RADIUS=0.015 FLOW_DSAFE=0.02
for kv in "$@"; do export "$kv"; done
if [ "$BITIDY_CB_RACK" = 1 ]; then export BITIDY_CB_RACK_YAW=0 BITIDY_CB_RACK_XY=0.17,0.2472; fi
cd $W/IsaacLabTutorial
cp $W/bimanual/*.py src/isaaclab_tutorial/tasks/bimanual/ 2>/dev/null
LOG=$W/wx/v4res_${MODE}_$TAG.log
env | grep -E '^(V4|V4R|MJ|BITIDY|WX)_' | sort > $W/wx/v4res_${MODE}_$TAG.env
echo "V4RES_RUN mode=$MODE tag=$TAG $(date)" > $LOG
T=BiTidy-CupBasket-Wrist-SO101
CB=isaaclab_tutorial.tasks.bimanual.v4res.install_v4res
if [ "$MODE" = train ]; then
  uv run isaaclab train --rl_library rsl_rl --task $T --num_envs ${N:-256} --seed ${SEED:-7} --run_name $TAG \
    --max_iterations ${IT:-300} --external_callback $CB presets=newton_mjwarp \
    agent.algorithm.gamma=${GAMMA:-0.998} agent.algorithm.learning_rate=${LR:-1e-4} agent.algorithm.desired_kl=0.005 \
    agent.actor.distribution_cfg.init_std=${STD:-0.3} agent.num_steps_per_env=${NSTEP:-48} agent.save_interval=${SAVE:-25} >> $LOG 2>&1
else
  CK=${CK:-$(find logs -name 'model_*.pt' -path "*bitidy_cup_basket/*dummy*" | sort -V | tail -1)}
  uv run isaaclab play --rl_library rsl_rl --task $T --num_envs ${N:-256} --seed ${SEED:-5} --checkpoint "$CK" \
    --visualizer none --external_callback $CB presets=newton_mjwarp >> $LOG 2>&1
fi
echo "V4RES_EXIT=$? $(date)" >> $LOG
