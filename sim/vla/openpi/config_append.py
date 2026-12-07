

# ---------------------------------------------------------------- bimanual SO-101 cup / bowl -> basket (appended)
from openpi.policies import so101_policy  # noqa: E402


@dataclasses.dataclass(frozen=True)
class LeRobotSO101DataConfig(DataConfigFactory):
    """LeRobot dataset from sim/vla/convert_to_lerobot.py (+ real teleop episodes in the same layout). Arm joints are
    trained as deltas to the current state, grippers stay absolute (as Aloha); the prompt comes from each frame's task."""

    use_delta_joint_actions: bool = True
    slide: bool = False  # 14-dim V4 layout: 12 arm dims + left / right slide carriage (convert_to_lerobot.py --slide)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "images": {"top": "observation.images.top", "wrist_left": "observation.images.wrist_left",
                       "wrist_right": "observation.images.wrist_right"},
            "state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
        })])
        n = 14 if self.slide else 12
        data_transforms = _transforms.Group(inputs=[so101_policy.SO101Inputs()],
                                            outputs=[so101_policy.SO101Outputs(action_dim=n)])
        if self.use_delta_joint_actions:
            # arm joints + slides as deltas to the current state, grippers absolute
            mask = _transforms.make_bool_mask(5, -1, 5, -1, 2) if self.slide else _transforms.make_bool_mask(5, -1, 5, -1)
            data_transforms = data_transforms.push(inputs=[_transforms.DeltaActions(mask)],
                                                   outputs=[_transforms.AbsoluteActions(mask)])
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=data_transforms, model_transforms=model_transforms,
                                   action_sequence_keys=("action",))


_CONFIGS.append(TrainConfig(
    name="pi05_so101_cupbasket",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=30),  # 1 s of 30 Hz targets per chunk
    data=LeRobotSO101DataConfig(repo_id="so101_cupbasket_sim", base_config=DataConfig(prompt_from_task=True)),
    weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    num_train_steps=30_000,
    batch_size=128,
    num_workers=32,  # AV1 video decoding: 2 workers starve 8 A100s
    fsdp_devices=8,  # A100 40 GB: the pi0.5 train state (params + Adam + EMA ~50 GB) must be sharded over the 8 GPUs
    save_interval=2_500,
    keep_period=None,  # VM disk: keep only the latest checkpoint (a pi0.5 train state is tens of GB)
    log_interval=100,
))
# V4 collection (sim/mj planner on Isaac physics, slide-rail arms, soft Fin-Ray blades, D435): 14-dim state / action
_CONFIGS.append(dataclasses.replace(
    _CONFIGS[-1], name="pi05_so101_cupbasket_slide",
    save_interval=1_000,  # user 11/23: more checkpoints (~32 min at 1.9 s/step); pulled hourly for offline evaluation
    data=LeRobotSO101DataConfig(repo_id="so101_cupbasket_v4", slide=True, base_config=DataConfig(prompt_from_task=True))))
_CONFIGS_DICT = {c.name: c for c in _CONFIGS}
