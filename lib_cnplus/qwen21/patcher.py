"""Qwen-Image 2.1 Fun ControlNet Union."""

import torch

from ..unit import UnionPatcher
from .model import QwenImage21ControlBranch, config_from, is_control_branch
from .patch import Qwen21Run, registered


def native() -> bool:
    """Forge Neo has this ControlNet itself (its Qwen-Image 2.1 follows ComfyUI's names)."""
    from backend.nn import qwen21

    return hasattr(qwen21, "QwenImage21FunControl")


class QwenImage21ControlPatcher(UnionPatcher):
    NAME = "Qwen-Image 2.1 ControlNet"
    BASE = "Qwen-Image 2.1"
    SCALE = 16
    RGBA = True
    new_run = Qwen21Run
    runs = staticmethod(registered)

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        if not is_control_branch(state_dict) or native():
            return None
        return QwenImage21ControlPatcher(ckpt_path)

    @staticmethod
    def build(state_dict, metadata):
        shapes = {k: tuple(v.shape) for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
        return QwenImage21ControlBranch, config_from(shapes), QwenImage21ControlPatcher.NAME

    def fits(self, model):
        return type(model).__name__ == "QwenImage21Transformer2DModel"

    def register(self, unet, run):
        run.register(unet)
