#!/bin/bash
# evcfg.sh <name> <full_weights.pt> [guidance scale=1.0] [shards="s5 s6 s7 s7b"]: standard 320-episode eval of a RECAP CFG
# policy through evrl.sh (official RLinf eval, model_type cfg_model, positive guidance prompt).
name=$1; ck=$2; w=${3:-1.0}; g=0
export EVX="rollout.model.model_type=cfg_model ++rollout.model.openpi.action_chunk=10 ++rollout.model.openpi.action_env_dim=14 ++rollout.model.openpi.cfgrl_guidance_scale=$w ++rollout.model.openpi.guidance_type=positive ++rollout.model.openpi.positive_only_conditional=true ++rollout.model.openpi.unconditional_prob=0.1 ++rollout.model.openpi.train_expert_only=false"
for sh in ${4:-s5 s6 s7 s7b}; do bash /home/USER/evrl.sh $name ${GPU:-$g} $sh $ck; g=$((g+1)); sleep 15; done
