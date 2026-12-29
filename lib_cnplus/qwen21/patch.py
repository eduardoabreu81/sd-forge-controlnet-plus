"""The Qwen-Image 2.1 control branch next to the base model, through Forge's block replacement hooks."""

from backend.utils import fp16_fix

from ..patching import ControlRun


class Qwen21Run(ControlRun):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layers = []
        self.stream = self.pristine = None

    def before_block(self, block_index, args):
        if block_index != self.layers[0]:
            return
        self.stream = self.pristine = None
        img = args["img"]
        height, width = self.hint.size
        self.active = self.in_range(args["transformer_options"])
        if self.active and img.shape[1] - args["prefix_len"] != height * width:
            self.active = False
            self.warn_size()
        if self.active:
            # the base block changes its input in place
            self.pristine = img.clone()

    def after_block(self, block_index, args, img):
        if not self.active:
            return img
        index, prefix_len = self.layers.index(block_index), args["prefix_len"]
        if index == 0:
            control = self.rows(self.hint.tensor(), img.shape[0], img).flatten(2).transpose(1, 2)
            self.stream = self.branch.init_stream(self.pristine, control, prefix_len)
            self.pristine = None
        self.stream, skip = self.branch.step(index, self.stream, args["mod"], args["pe"], args["attn_fn"], prefix_len,
                                             args["transformer_options"])
        if index == len(self.layers) - 1:
            self.stream = None
        if self.region is not None:
            skip[:, prefix_len:] *= self.rows(self.region, img.shape[0], img).flatten(2).transpose(1, 2)
        return fp16_fix(img.add_(skip, alpha=self.strength))

    def register(self, unet) -> None:
        base, own = len(unet.model.diffusion_model.transformer_blocks), len(self.branch.control_blocks)
        if base % own:
            raise ValueError(f"this ControlNet has {own} blocks, which do not fit the {base} blocks of the model")
        self.layers = list(range(0, base, base // own))
        replaced = unet.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
        for i in self.layers:
            previous = replaced.get(("single_block", i))
            unet.set_model_patch_replace(BlockPatch(self, i, previous), "dit", "single_block", i)


class BlockPatch:
    def __init__(self, control: Qwen21Run, block_index: int, previous=None):
        self.control = control
        self.block_index = block_index
        self.previous = previous

    def __call__(self, args, extra):
        self.control.before_block(self.block_index, args)
        out = extra["original_block"](args) if self.previous is None else self.previous(args, extra)
        out["img"] = self.control.after_block(self.block_index, args, out["img"])
        return out


def registered(unet) -> list[Qwen21Run]:
    """The runs already on this unet, from the last to the first."""
    patch = unet.model_options["transformer_options"].get("patches_replace", {}).get("dit", {}).get(("single_block", 0))
    found = []
    while isinstance(patch, BlockPatch):
        found.append(patch.control)
        patch = patch.previous
    return found
