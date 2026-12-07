"""recap_so101_patch.py <RLinf root>: robot-type entries "so101_v4" for RLinf's RECAP pipeline (12/4 glue, idempotent).

RLinf's RECAP code keeps a small per-robot table in three places (dataset key names + the openpi input transform); this
adds our bimanual SO-101 (3 cameras, 14-dim state / action) next to libero / franka. No algorithm code is touched.
  1 rlinf/data/datasets/recap/value_dataset.py            _REPACK_KEYS + _build_transform
  2 examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py   KEY_MAPPINGS
  3 rlinf/models/embodiment/value_model/recap/checkpoint_utils.py                build_input_transforms
"""
import sys

root = sys.argv[1].rstrip("/")
MARK = "# nvcomp-recap"


def patch(rel, edits):
    p = f"{root}/{rel}"
    s = open(p, encoding="utf-8").read()
    if MARK in s:
        print("already patched", rel)
        return
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"{rel}: anchor found {s.count(old)} times (want 1):\n{old}")
        s = s.replace(old, new)
    open(p + ".bak_recap", "w", encoding="utf-8", newline="\n").write(open(p, encoding="utf-8").read())
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("patched", rel)


patch("rlinf/data/datasets/recap/value_dataset.py", [
    ('''_REPACK_KEYS = {
''', '''_REPACK_KEYS = {
    "so101_v4": {  # nvcomp-recap: bimanual SO-101 V4 basket task (LeRobot v2.1 keys of our sim datasets)
        "observation/image": "observation.images.top",
        "observation/wrist_image": "observation.images.wrist_left",
        "observation/extra_view_image": "observation.images.wrist_right",
        "observation/state": "observation.state",
        "actions": "action",
        "prompt": "prompt",
    },
'''),
    ('''        elif robot in ("franka", "franka_co_train"):
            transforms_list.append(
                franka_policy.FrankaEEInputs(
                    action_dim=action_dim,
                    model_type=model_type_enum,
                )
            )
''', '''        elif robot in ("franka", "franka_co_train"):
            transforms_list.append(
                franka_policy.FrankaEEInputs(
                    action_dim=action_dim,
                    model_type=model_type_enum,
                )
            )
        elif robot == "so101_v4":  # nvcomp-recap
            from rlinf.models.embodiment.openpi.policies import so101_v4_policy

            transforms_list.append(so101_v4_policy.SO101V4Inputs())
'''),
])

patch("examples/offline_rl/advantage_labeling/recap/process/compute_advantages.py", [
    ('''KEY_MAPPINGS = {
''', '''KEY_MAPPINGS = {
    "so101_v4": {  # nvcomp-recap: bimanual SO-101 V4 basket task
        "observation.images.top": "observation/image",
        "observation.images.wrist_left": "observation/wrist_image",
        "observation.images.wrist_right": "observation/extra_view_image",
        "observation.state": "observation/state",
        "task": "prompt",
    },
'''),
])

patch("rlinf/models/embodiment/value_model/recap/checkpoint_utils.py", [
    ('''    else:
        raise ValueError(f"Unknown environment type: {env_type}")
''', '''    elif env_type == "so101_v4":  # nvcomp-recap
        from rlinf.models.embodiment.openpi.policies import so101_v4_policy

        input_transforms.append(_openpi_transforms.InjectDefaultPrompt(default_prompt))
        input_transforms.append(so101_v4_policy.SO101V4Inputs())

    else:
        raise ValueError(f"Unknown environment type: {env_type}")
'''),
])
# 4 CFG policy inference (rollout / eval). Two things the stock code path does not cover for our model:
#   a) the third camera: the standard openpi adapter forwards env_obs["extra_view_images"], the CFG obs_processor does not;
#   b) pi0.5 with discrete_state_input=True (state tokens inside the prompt, as mixH was trained): the guidance prompts
#      are tokenised without the state -> "State is required". They now go through the same input pipeline as the main
#      prompt (training already tokenises all three prompts with the state: TokenizePromptWithGuidance).
# The guidance arithmetic (v = (1 - w) v_uncond + w v_cond) is untouched.
patch("rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py", [
    ('''        if env_obs["wrist_images"] is not None:
            processed_obs["observation/wrist_image"] = env_obs["wrist_images"]
        return processed_obs
''', '''        if env_obs["wrist_images"] is not None:
            processed_obs["observation/wrist_image"] = env_obs["wrist_images"]
        if env_obs.get("extra_view_images") is not None:  # nvcomp-recap (as in openpi/apxinf_adapter.py)
            processed_obs["observation/extra_view_image"] = env_obs["extra_view_images"]
        return processed_obs
'''),
    ('''                positive_guidance_prompt = obs["positive_guidance_prompt"][i]
                positive_guidance_dict = self._tokenize_transform(
                    {"prompt": positive_guidance_prompt}
                )
                negative_guidance_prompt = obs["negative_guidance_prompt"][i]
                negative_guidance_dict = self._tokenize_transform(
                    {"prompt": negative_guidance_prompt}
                )
''', '''                positive_guidance_prompt = obs["positive_guidance_prompt"][i]
                negative_guidance_prompt = obs["negative_guidance_prompt"][i]
                if getattr(self._tokenize_transform, "discrete_state_input", False):  # nvcomp-recap
                    positive_guidance_dict = self._input_transform(
                        {**sample, "prompt": positive_guidance_prompt}
                    )
                    negative_guidance_dict = self._input_transform(
                        {**sample, "prompt": negative_guidance_prompt}
                    )
                else:
                    positive_guidance_dict = self._tokenize_transform(
                        {"prompt": positive_guidance_prompt}
                    )
                    negative_guidance_dict = self._tokenize_transform(
                        {"prompt": negative_guidance_prompt}
                    )
'''),
])
print("RECAP_SO101_PATCH_OK")
