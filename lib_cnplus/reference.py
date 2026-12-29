"""Control LoRAs that read the control image as a reference picture: the LoRA goes on the model, the image goes to
the text encoder with the prompt and, as latents, next to the picture being made.

The text is encoded before sampling and Forge keeps the result for the next generation, so this takes part twice:
when a batch starts (activate, from the extension's own script) and when each sampling pass starts (the control unit).
"""

import hashlib
import math
import sys

import torch

from . import lora
from .unit import PlusPatcher, same_images

_KEY = "controlnet_plus_references"
# the signature of the images the prompts kept by Forge were encoded with, and how to undo the change on the model
_encoded = None
_undo = None


def shrink(image: torch.Tensor, area: int) -> torch.Tensor:
    """[1, 3, H, W], never enlarged."""
    height, width = image.shape[-2:]
    scale = min(1.0, math.sqrt(area / (height * width)))
    size = max(1, round(height * scale)), max(1, round(width * scale))
    return image if size == (height, width) else torch.nn.functional.interpolate(image, size=size, mode="area")


class References:
    """The control images of one generation, in the units' order, for one kind of model (family)."""

    def __init__(self, family):
        self.family = family
        self.images = []
        self.latents = []
        self.passed = None

    def signature(self):
        digest = hashlib.sha256()
        for image in self.images:
            digest.update(str(tuple(image.shape)).encode())
            digest.update(image.contiguous().numpy().tobytes())
        return self.family.__name__, digest.hexdigest()

    def begin(self, process) -> bool:
        """Whether this starts a sampling pass: the latents of the pass before are dropped."""
        current = getattr(process, "iteration", 0), bool(process.is_hr_pass)
        if self.passed == current:
            return False
        self.passed, self.latents = current, []
        return True


def encode_alone(process) -> None:
    """Forge's "Batch Prompt Encoding" keeps the prompts of a group of generations by their text; here each one also
    depends on its control image, so this generation does not take part."""
    option = "deferred_sampling_group_size"
    opts = getattr(sys.modules.get("modules.shared"), "opts", None)
    if option in getattr(opts, "data_labels", ()):
        # a new dict: the generations of a script can share theirs
        process.override_settings = {**(process.override_settings or {}), option: 1}


def of(process) -> References | None:
    return process.__dict__.get(_KEY)


def forget(process) -> None:
    """Before a generation: the same process can run twice, or be a copy of one that ran."""
    process.__dict__.pop(_KEY, None)


def activate(process) -> None:
    """Before the prompts of a batch are encoded: have them see this generation's control images, and no others."""
    global _encoded, _undo
    references = of(process)
    signature = references.signature() if references else None
    if signature != _encoded:
        process.clear_prompt_cache()
        _encoded = signature
    if _undo is not None:
        _undo()
        _undo = None
    if references is None:
        return

    model = process.sd_model
    own = model.__dict__.get("get_learned_conditioning")

    @torch.inference_mode()
    def encode(prompt):
        return references.family.encode_prompt(model, prompt, references.images)

    def undo():
        if own is None:
            model.__dict__.pop("get_learned_conditioning", None)
        else:
            model.get_learned_conditioning = own

    model.get_learned_conditioning = encode
    _undo = undo


def start_pass(process) -> None:
    """When a sampling pass starts, whether or not a unit takes part in it."""
    references = of(process)
    if references is not None and references.begin(process):
        references.family.set_latents(process.sd_model, references.latents)


class ReferenceLoraPatcher(PlusPatcher):
    """A family of control LoRAs. The class methods are what differs between models."""

    @classmethod
    def encode_prompt(cls, sd_model, prompt, images):
        raise NotImplementedError

    @classmethod
    def encode_control(cls, sd_model, image, height, width) -> torch.Tensor:
        """The latents of a control image at the size of the latent being made."""
        raise NotImplementedError

    @classmethod
    def set_latents(cls, sd_model, latents) -> None:
        raise NotImplementedError

    @classmethod
    def missing(cls, sd_model) -> str | None:
        """What the user has to change before this can work."""
        return None

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        self.ready = False
        warn = self.warner(process)
        if not self.fits(process.sd_model.forge_objects.unet.model.diffusion_model):
            return
        if problem := self.missing(process.sd_model):
            warn(f"{problem}; it was left out")
            return
        if not isinstance(params.control_cond, torch.Tensor):
            warn("the preprocessor made no picture, so it was left out")
            return
        cond = same_images(params.control_cond.float().cpu())
        if cond.shape[0] > 1:
            warn("the first control image is used for every picture of a batch")
        references = of(process)
        if references is None:
            references = process.__dict__[_KEY] = References(type(self))
            encode_alone(process)
        # the inpaint preprocessors' -1 has no meaning here
        references.images.append(cond[:1].clamp(0, 1))
        self.ready = True

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        warn = self.warner(process)
        if not self.usable(process, kwargs.get("unit"), warn) or not self.ready:
            return
        if mask is not None:
            warn("a mask does not limit this ControlNet")
        if self.start_percent > 0 or self.end_percent < 1:
            warn("Starting and Ending Control Step do not apply to this ControlNet")
        sd_model = process.sd_model
        height, width = kwargs["x"].shape[-2:]

        references = of(process)
        references.begin(process)
        image = same_images(cond.float().cpu())[:1].clamp(0, 1)
        latent = self.encode_control(sd_model, image, height, width)
        references.latents.append(latent)
        self.set_latents(sd_model, references.latents)

        unet, found = self.patch(sd_model.forge_objects.unet, latent)
        if not found:
            warn("the LoRA has no layer of this model, so it changes nothing")
        sd_model.forge_objects.unet = unet

    def patch(self, unet, latent):
        """(the unet with the LoRA, how many of its layers were found)."""
        return lora.apply(unet, lora.read(self.path), self.path, self.strength)
