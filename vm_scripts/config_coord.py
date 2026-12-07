
# ---------------------------------------------------------------- nvcomp 11/26: distill the coordinator into pi0.5
# Fine-tune the colleague's pi05_so101_cupbasket_slide step-29999 params on coordinator demos (both arms at once),
# one H100 (no FSDP, no EMA), the colleague's norm stats kept (same action normalization as the baseline).
import os as _os  # noqa: E402

_NV_CK = _os.environ.get("NV_BASE_CK", "/home/USER/v4w/ckpt/29999")
_NV_REPO = _os.environ.get("NV_REPO", "so101_coord_v1")
_NV_STEPS = int(_os.environ.get("NV_STEPS", "8000"))
_CONFIGS.append(dataclasses.replace(
    _CONFIGS_DICT["pi05_so101_cupbasket_slide"], name="pi05_so101_coord",
    data=LeRobotSO101DataConfig(repo_id=_NV_REPO, slide=True,
                                assets=AssetsConfig(assets_dir=f"{_NV_CK}/assets", asset_id="so101_cupbasket_v4"),
                                base_config=DataConfig(prompt_from_task=True)),
    weight_loader=weight_loaders.CheckpointWeightLoader(f"{_NV_CK}/params"),
    num_train_steps=_NV_STEPS,
    batch_size=int(_os.environ.get("NV_BATCH", "32")),
    fsdp_devices=1,
    num_workers=16,
    ema_decay=None,
    lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(300, _NV_STEPS // 4), peak_lr=float(_os.environ.get("NV_LR", "1e-5")),
                                               decay_steps=_NV_STEPS, decay_lr=1e-6),
    save_interval=1_000,
    keep_period=None,
))
_CONFIGS_DICT = {c.name: c for c in _CONFIGS}
