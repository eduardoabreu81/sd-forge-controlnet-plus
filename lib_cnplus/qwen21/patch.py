"""The control branch of one generation, run next to the base model through Forge's block replacement hooks."""

import torch
from backend.utils import fp16_fix

from .model import CONTROL_IN_DIM, LATENT_CHANNELS


def build_hint(control: torch.Tensor | None, keep: torch.Tensor | None, source: torch.Tensor | None) -> torch.Tensor:
    """[N, 129, h, w]: control latent | keep mask (1 where the picture stays) | masked source latent, with zeros for
    what is not given."""
    like = control if control is not None else source
    n, _, h, w = like.shape
    hint = torch.zeros(n, CONTROL_IN_DIM, h, w, dtype=torch.float32)
    if control is not None:
        hint[:, :LATENT_CHANNELS] = control
    if source is not None:
        hint[:, LATENT_CHANNELS:LATENT_CHANNELS + 1] = keep
        hint[:, LATENT_CHANNELS + 1:] = source
    return hint


class ControlPatch:
    """hint: [N, 129, h, w]. region: [1 or N, 1, h, w], how much of the control each part of the picture gets.
    sigma_range: called on every step, since Forge sets the shift late."""

    def __init__(self, branch, hint, strength=1.0, start=0.0, end=1.0, region=None, sigma_range=None, warn=print,
                 inpaint=False):
        self.branch = branch
        self.hint = hint.flatten(2).transpose(1, 2)
        self.strength = strength
        self.start, self.end = start, end
        self.region = None if region is None else region.flatten(2).transpose(1, 2)
        self.sigma_range = sigma_range or (lambda start, end: (float("inf"), 0.0))
        self.warn = warn
        self.inpaint = inpaint
        self.layers = []
        self.active = False
        self.stream = self.pristine = None
        self._warned = set()

    # one unit gives the control image and another the inpainting: the model was trained to take both at once
    def merge(self, other: "ControlPatch") -> bool:
        same = (self.branch is other.branch and self.inpaint != other.inpaint and self.strength == other.strength
                and (self.start, self.end) == (other.start, other.end) and self.hint.shape == other.hint.shape
                and self.region is None and other.region is None and not self.merged)
        if same:
            self.hint = self.hint + other.hint
            self.inpaint = None
        return same

    @property
    def merged(self) -> bool:
        return self.inpaint is None

    def _warn_once(self, message):
        if message not in self._warned:
            self._warned.add(message)
            self.warn(message)

    def _rows(self, rows, batch, like):
        """The rows for this call's batch: Forge joins the prompt and the negative prompt into one."""
        if rows.shape[0] not in (1, batch):
            if batch % rows.shape[0] == 0:
                rows = rows.repeat(batch // rows.shape[0], 1, 1)
            else:
                self._warn_once("the batch was split, so the first control image is used for every picture")
                rows = rows[:1]
        return rows.to(device=like.device, dtype=like.dtype)

    def before_block(self, block_index, args):
        if block_index != self.layers[0]:
            return
        self.stream = self.pristine = None
        img, prefix_len = args["img"], args["prefix_len"]
        sigma = float(args["transformer_options"]["sigmas"].max())
        first, last = self.sigma_range(self.start, self.end)
        self.active = self.strength != 0 and last <= sigma <= first
        if self.active and img.shape[1] - prefix_len != self.hint.shape[1]:
            self.active = False
            self._warn_once("the picture is being made in tiles or at another size, which this ControlNet does not "
                            "support yet: it was left out")
        if self.active:
            # the base block changes its input in place
            self.pristine = img.clone()

    def after_block(self, block_index, args, img):
        if not self.active:
            return img
        index, prefix_len = self.layers.index(block_index), args["prefix_len"]
        if index == 0:
            control = self._rows(self.hint, img.shape[0], img)
            self.stream = self.branch.init_stream(self.pristine, control, prefix_len)
            self.pristine = None
        self.stream, skip = self.branch.step(index, self.stream, args["mod"], args["pe"], args["attn_fn"], prefix_len,
                                             args["transformer_options"])
        if index == len(self.layers) - 1:
            self.stream = None
        if self.region is not None:
            skip[:, prefix_len:] *= self._rows(self.region, img.shape[0], img)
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
    def __init__(self, control: ControlPatch, block_index: int, previous=None):
        self.control = control
        self.block_index = block_index
        self.previous = previous

    def __call__(self, args, extra):
        self.control.before_block(self.block_index, args)
        out = extra["original_block"](args) if self.previous is None else self.previous(args, extra)
        out["img"] = self.control.after_block(self.block_index, args, out["img"])
        return out


def registered(unet) -> list[ControlPatch]:
    """The control patches already on this unet, from the last to the first."""
    patch = unet.model_options["transformer_options"].get("patches_replace", {}).get("dit", {}).get(("single_block", 0))
    found = []
    while isinstance(patch, BlockPatch):
        found.append(patch.control)
        patch = patch.previous
    return found
