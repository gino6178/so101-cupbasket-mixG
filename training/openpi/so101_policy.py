"""openpi policy transforms for the bimanual SO-101 cup / bowl -> basket task (copied into openpi/src/openpi/policies/).

Dataset / robot side (LeRobot keys after the repack transform):
  images: {"top": D435 RGB, "wrist_left": ..., "wrist_right": ...}  (CHW, uint8 or float in [0, 1])
  state:  12 = left (pan, lift, elbow, wrist_flex, wrist_roll, gripper) + right (same), rad
  actions (training): [horizon, 12] absolute joint targets, same order
Model side (pi0 / pi0.5): base_0_rgb = top, left_wrist_0_rgb / right_wrist_0_rgb = wrists; state / actions are padded
to the model's action_dim by the model transforms. Outputs: the first 12 action dims.
Slide-rail layout (V4 episodes, ``SO101Outputs(action_dim=14)``): state / actions 14 = the 12 above + left / right slide
carriage position (m, robot +x).
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms


def make_so101_example() -> dict:
    return {
        "state": np.zeros((12,), np.float32),
        "images": {
            "top": np.random.randint(256, size=(3, 180, 320), dtype=np.uint8),
            "wrist_left": np.random.randint(256, size=(3, 168, 224), dtype=np.uint8),
            "wrist_right": np.random.randint(256, size=(3, 168, 224), dtype=np.uint8),
        },
        "prompt": "put the pink bowl in the green basket",
    }


def _img(img) -> np.ndarray:
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).clip(0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[0] == 3:
        img = einops.rearrange(img, "c h w -> h w c")
    return img


@dataclasses.dataclass(frozen=True)
class SO101Inputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        ims = data["images"]
        top = _img(ims["top"])
        out = {
            "image": {"base_0_rgb": top, "left_wrist_0_rgb": _img(ims["wrist_left"]), "right_wrist_0_rgb": _img(ims["wrist_right"])},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.True_},
            "state": np.asarray(data["state"], np.float32),
        }
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], np.float32)
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class SO101Outputs(transforms.DataTransformFn):
    action_dim: int = 12  # 14 with the slide rails

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}
