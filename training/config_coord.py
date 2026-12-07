
# ---------------------------------------------------------------- pi05_so101_coord (append to openpi src/openpi/training/config.py,
# after the SO-101 block from yu9bryan/so101-v4-handoff sim/vla/openpi/config_append.py)
# Fine-tune from an existing SO-101 checkpoint (NV_BASE_CK: a folder with params/ and assets/) on a LeRobot dataset
# (NV_REPO under HF_LEROBOT_HOME). The base checkpoint's norm stats are kept (same action normalization). No EMA.
# Env: NV_BASE_CK, NV_ASSET, NV_REPO, NV_STEPS, NV_LR, NV_BATCH, NV_FSDP, NV_WORKERS.
import os as _os  # noqa: E402

_NV_CK = _os.environ.get("NV_BASE_CK", "/path/to/base_checkpoint")
_NV_REPO = _os.environ.get("NV_REPO", "so101_coord_v1")
_NV_STEPS = int(_os.environ.get("NV_STEPS", "8000"))
_CONFIGS.append(dataclasses.replace(
    _CONFIGS_DICT["pi05_so101_cupbasket_slide"], name="pi05_so101_coord",
    data=LeRobotSO101DataConfig(repo_id=_NV_REPO, slide=True,
                                assets=AssetsConfig(assets_dir=f"{_NV_CK}/assets", asset_id=_os.environ.get("NV_ASSET", "so101_cupbasket_v4")),
                                base_config=DataConfig(prompt_from_task=True)),
    weight_loader=weight_loaders.CheckpointWeightLoader(f"{_NV_CK}/params"),
    num_train_steps=_NV_STEPS,
    batch_size=int(_os.environ.get("NV_BATCH", "32")),
    fsdp_devices=int(_os.environ.get("NV_FSDP", "1")),
    num_workers=int(_os.environ.get("NV_WORKERS", "16")),
    ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(300, _NV_STEPS // 4), peak_lr=float(_os.environ.get("NV_LR", "1e-5")),
                                               decay_steps=_NV_STEPS, decay_lr=1e-6),
    save_interval=1_000,
    keep_period=None,
))
_CONFIGS_DICT = {c.name: c for c in _CONFIGS}
