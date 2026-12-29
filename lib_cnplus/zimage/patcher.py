"""Z-Image (Turbo) Fun ControlNet: Union, its lite version and Tile."""

from .. import hooks
from ..unit import UnionPatcher
from .model import ZImageControlBranch, config_from, convert, is_control_branch
from .patch import ZImageRun


def native() -> bool:
    """Forge Neo has this ControlNet itself (its Z-Image follows ComfyUI's names)."""
    from backend.nn import lumina

    return hasattr(lumina, "ZImage_Control")


class ZImageControlPatcher(UnionPatcher):
    NAME = "Z-Image ControlNet"
    BASE = "Z-Image"
    GRAY_BLANK = True
    new_run = ZImageRun
    runs = staticmethod(hooks.runs)

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        if not is_control_branch(state_dict) or native():
            return None
        return ZImageControlPatcher(ckpt_path)

    @staticmethod
    def build(state_dict, metadata):
        convert(state_dict)
        return ZImageControlBranch, config_from(state_dict), ZImageControlPatcher.NAME

    def fits(self, model):
        # Lumina 2 is the same class, without the padding
        return type(model).__name__ == "NextDiT" and model.pad_tokens_multiple is not None

    def takes_inpaint(self, branch):
        return branch.channels > 16

    def register(self, unet, run):
        run.register(unet)
