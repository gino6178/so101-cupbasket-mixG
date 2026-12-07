#!/bin/bash
# wx_run.sh <mode> <tag> [KEY=VAL ...]: one Isaac Lab play job on the wrist task. Log ~/wx/<mode>_<tag>.log
#   dagger : online DAgger of the student from the teacher (BITIDY_BCRNN + BITIDY_RESIDUAL); writes ~/wx/<tag>.pt
#   evala  : (a) teacher, privileged state           evalb : (b) teacher on coarse overhead poses (no images)
#   evalc  : (c) student WX_STUDENT (default ~/wx/<tag>.pt)
#   video  : zoomed render (4 envs) of BITIDY_SCRIPT (default the student) -> ~/wx/vid_<tag>/
# Env: WX_N (envs; 512 dagger / 1024 eval), SEED, WX_CAMS (auto), WX_ENVFILE, any WX_* / BITIDY_* (geometry) override.
export PATH=$HOME/.local/bin:$PATH
# the wx_*.py next to this script (WX_SRC overrides) go into the package
SRC=${WX_SRC:-$(cd "$(dirname "$0")" && pwd)}
export BITIDY_BCRNN=${BITIDY_BCRNN:-$HOME/bcx_e1A_r3.pt} BITIDY_RESIDUAL=${BITIDY_RESIDUAL:-$HOME/cbres2_400.pt}
MODE=$1; TAG=$2; shift 2
for kv in "$@"; do export "$kv"; done
# WX_ENVFILE=<file of KEY=VAL lines> (e.g. the new geometry ~/cb3_geo.env) is exported too; explicit KEY=VAL args win
if [ -n "$WX_ENVFILE" ]; then set -a; . "$WX_ENVFILE"; set +a; for kv in "$@"; do export "$kv"; done; fi
mkdir -p ~/wx
cd ~/IsaacLabTutorial
cp ~/bimanual/*.py $SRC/wx_*.py src/isaaclab_tutorial/tasks/bimanual/
CK=$(find logs -name 'model_*.pt' -path "*bitidy_cup_basket/*dummy*" | sort -V | tail -1)
TASK=BiTidy-CupBasket-Wrist-SO101; CB=install_eval; N=${WX_N:-1024}; SD=${SEED:-5}
case $MODE in
  fsac) CB=install_fsac; N=${WX_N:-512}; SD=${SEED:-1}; export WX_OUT=${WX_OUT:-$HOME/wx/${TAG}_fs.pt} ;;
  dagger) CB=install_dagger; N=${WX_N:-512}; SD=${SEED:-1}; export WX_OUT=${WX_OUT:-$HOME/wx/$TAG.pt} ;;
  evala) export BITIDY_SCRIPT=residual:ResidualScript WX_CAMS=${WX_CAMS:-0} ;;
  evalb) export BITIDY_SCRIPT=wx_student:CoarseTeacher WX_CAMS=${WX_CAMS:-0} ;;
  evale) export BITIDY_SCRIPT=wx_est:EstTeacher WX_CAMS=${WX_CAMS:-1} ;;
  evalc) export BITIDY_SCRIPT=${WX_EVALC_SCRIPT:-wx_student:StudentScript} WX_STUDENT=${WX_STUDENT:-$HOME/wx/$TAG.pt} ;;
  video) export BITIDY_SCRIPT=${BITIDY_SCRIPT:-wx_student:StudentScript} WX_STUDENT=${WX_STUDENT:-$HOME/wx/$TAG.pt} \
           WX_VIDEO_DIR=${WX_VIDEO_DIR:-$HOME/wx/vid_$TAG} BITIDY_RENDER_STEPS=${BITIDY_RENDER_STEPS:-1800} \
           BITIDY_EYE=${BITIDY_EYE:-0.16,-0.55,0.40} BITIDY_LOOK=${BITIDY_LOOK:-0.16,0,0.05}
         TASK=$TASK-Render; CB=install_video; N=${WX_N:-4}; SD=${SEED:-9} ;;
  inputs) export BITIDY_SCRIPT=${BITIDY_SCRIPT:-wx_student:StudentScript} WX_STUDENT=${WX_STUDENT:-$HOME/wx/$TAG.pt}            WX_VIDEO_DIR=${WX_VIDEO_DIR:-$HOME/wx/inp_$TAG} BITIDY_RENDER_STEPS=${BITIDY_RENDER_STEPS:-1350}            BITIDY_EYE=${BITIDY_EYE:-0.17,-0.95,0.80} BITIDY_LOOK=${BITIDY_LOOK:-0.17,0,0.02}
         TASK=$TASK-Render; CB=install_inputs; N=${WX_N:-4}; SD=${SEED:-9} ;;
  segdata) export BITIDY_SCRIPT=${BITIDY_SCRIPT:-residual:ResidualScript} WX_SEG_COLLECT=1 WX_SEG_DIR=${WX_SEG_DIR:-$HOME/wx/segdata}
         CB=install_segdata_cb; N=${WX_N:-256}; SD=${SEED:-3} ;;
  wsegdata) export BITIDY_SCRIPT=${BITIDY_SCRIPT:-residual:ResidualScript} WX_WSEG_COLLECT=1 WX_CAMS=1 WX_SEG_DIR=${WX_SEG_DIR:-$HOME/wx/wsegdata}
         CB=install_wsegdata_cb; N=${WX_N:-256}; SD=${SEED:-3} ;;
  vlarec) export BITIDY_SCRIPT=${BITIDY_SCRIPT:-oracle_cup_basket_v2:CupBasketScriptV2} WX_CAMS=1 WX_VLA_DIR=${WX_VLA_DIR:-$HOME/wx/vla}
         CB=install_vla_record_cb; N=${WX_N:-64}; SD=${SEED:-21} ;;
  # v4rec (11/23): VLA data from oracle V4 = the sim/mj planner (imported) under Isaac physics, Fin-Ray PRB blades, D435
  # collection scene; npz in vla_record / mj_replay format -> WX_VLA_DIR. Needs on the machine: $V4_REPO/sim/mj,
  # $V4_REPO/sim/bimanual/oracle_v4_geom.json, $V4_REPO/cad/{finray/prb,finray/usd,finray/wrist_cam_mount_link.stl,slide/usd},
  # mujoco + scipy + trimesh in the Isaac venv, and so101-carry-rl pieces for the MuJoCo layout scene (MJ_SO101 =
  # .../ext/sim2real/assets/so101/so101_new_calib.xml, MJ_FINRAY_DIR = .../assets/finray; src/carry next to assets/).
  # Rack episodes: BITIDY_CB_RACK=1. V4 geometry wins over WX_ENVFILE (arm roots on the MuJoCo pan axes).
  v4rec) R4=${V4_REPO:-$(dirname "$SRC")}
         export V4_REPO=$R4 BITIDY_SCRIPT=oracle_cup_basket_v4:CupBasketScriptV4 V4_REC=${V4_REC:-1} WX_CAMS=1 \
           WX_VLA_DIR=${WX_VLA_DIR:-$HOME/wx/vla_v4} V4_OUT=${V4_OUT:-$HOME/wx/v4rec_$TAG} WX_VLA_TAG=${WX_VLA_TAG:-$TAG} \
           BITIDY_CB_SLIDE=1 BITIDY_CB_SLIDE_JOINT=1 BITIDY_CB_SLIDE_NOISE=0 \
           BITIDY_CB_LEFT_X=${V4_LEFT_X:--0.09024} BITIDY_CB_FACING_X=${V4_FACING_X:-0.43024} BITIDY_CB_IN_L=${BITIDY_CB_IN_L:-0.18} BITIDY_CB_IN_W=${BITIDY_CB_IN_W:-0.12} BITIDY_CB_DIMS_PATCH=nvcomp-dims \
           BITIDY_CB_BASE_JITTER=0 BITIDY_CB_BASE_YAW=0 BITIDY_CB_BASE_BACK=0 BITIDY_CB_BASE_SIDE=0 \
           BITIDY_CB_EPISODE_S=100000 BITIDY_NO_SUCCESS_END=1 WX_ARM_ACTION_SCALE=1.0 BITIDY_CB_OPEN_DEG=22.92 \
           BITIDY_DESK_XY=${BITIDY_DESK_XY:-1.2,1.3} WX_SLIDE_DIR=${WX_SLIDE_DIR:-$R4/cad/slide/usd} \
           WX_GRIPPER=${WX_GRIPPER:-finray} WX_FINRAY_PRB=${WX_FINRAY_PRB:-1} WX_DISTRACTORS=${WX_DISTRACTORS:-0} \
           MJ_FINRAY=${MJ_FINRAY:-prb} MJ_RAND_BASE=0 MJ_RAND_PHYS=${MJ_RAND_PHYS:-1} \
           WX_TOP_POSE=${WX_TOP_POSE:-D435} WX_REAL=${WX_REAL:-1} BITIDY_CB_PALETTE=${BITIDY_CB_PALETTE:-paint9} \
           BITIDY_CB_PHYS=${BITIDY_CB_PHYS:-gains,joints,mass,mat} WX_ENV_SPACING=${WX_ENV_SPACING:-6}
         if [ "${BITIDY_CB_RACK:-0}" = 1 ]; then export BITIDY_CB_RACK_YAW=${BITIDY_CB_RACK_YAW:-0} BITIDY_CB_RACK_XY=${BITIDY_CB_RACK_XY:-0.17,0.2472}; fi
         CB=install_v4; N=${WX_N:-16}; SD=${SEED:-21}; export V4_SEED=${V4_SEED:-$SD} ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
# the student without images needs no cameras
if [ "$MODE" = evalc ] || [ "$MODE" = dagger ]; then
  if [ "${WX_IMG:-1}" = 0 ]; then export WX_CAMS=${WX_CAMS:-0}; fi
  if [ "$MODE" = evalc ] && [ -z "$WX_CAMS" ]; then
    export WX_CAMS=$(cd ~ && ~/IsaacLabTutorial/.venv/bin/python -c "import torch,sys;print(int(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['cfg']['use_img']))" "$WX_STUDENT")
  fi
fi
P=newton_mjwarp
if [ "${WX_CAMS:-1}" = 1 ] || [ "${WX_TOP:-0}" = 1 ] || { [ "${WX_REAL:-0}" = 1 ] && [ "${WX_SYNTH:-0}" != 1 ]; } || [ "$MODE" = video ] || [ "$MODE" = inputs ]; then P=newton_mjwarp,newton_renderer; fi
LOG=~/wx/${MODE}_$TAG.log
echo "WX_RUN mode=$MODE tag=$TAG task=$TASK n=$N seed=$SD presets=$P cams=${WX_CAMS:-1} script=$BITIDY_SCRIPT student=$WX_STUDENT bcrnn=$BITIDY_BCRNN residual=$BITIDY_RESIDUAL $(date)" > $LOG
uv run isaaclab play --rl_library rsl_rl --task $TASK --num_envs $N --seed $SD --checkpoint "$CK" --visualizer none \
  --external_callback isaaclab_tutorial.tasks.bimanual.$(case $CB in install_segdata_cb) echo wx_seg.install_segdata;; install_wsegdata_cb) echo wx_seg.install_wsegdata;; install_vla_record_cb) echo vla_record.install_vla_record;; install_v4) echo oracle_cup_basket_v4.install_v4;; install_fsac) echo wx_fsac.install_fsac;; *) echo wx_student.$CB;; esac) presets=$P >> $LOG 2>&1
echo "WX_EXIT=$? $(date)" >> $LOG
