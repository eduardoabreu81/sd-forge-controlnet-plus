"""A union ControlNet as a control model of Forge Neo's own ControlNet units: from the unit's picture to the hint."""

import torch
import torch.nn.functional as F
from modules_forge.supported_controlnet import ControlModelPatcher

from . import inpaint, loading
from .patching import Hint


def fit(image: torch.Tensor, height: int, width: int, mode="bicubic") -> torch.Tensor:
    if image.shape[-2:] == (height, width):
        return image
    options = {} if mode == "nearest" else {"align_corners": False, "antialias": True}
    return F.interpolate(image, size=(height, width), mode=mode, **options)


def same_images(images: torch.Tensor) -> torch.Tensor:
    """A batch made from a single control image goes in once."""
    return images[:1] if images.shape[0] > 1 and bool((images == images[:1]).all()) else images


def sigma_range(predictor):
    def ask(start, end):
        return (float("inf") if start <= 0 else float(predictor.percent_to_sigma(start)),
                float(predictor.percent_to_sigma(end)))
    return ask


class PlusPatcher(ControlModelPatcher):
    """NAME and BASE are for the messages; fits(diffusion_model) tells whether the loaded checkpoint is the one."""

    NAME = BASE = ""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def fits(self, model) -> bool:
        raise NotImplementedError

    def warner(self, process):
        def warn(message):
            print(f"[ControlNet Plus] {self.NAME}: {message}")
            process.comment(f"{self.NAME}: {message}.")
        return warn

    def usable(self, process, unit, warn) -> bool:
        if not self.fits(process.sd_model.forge_objects.unet.model.diffusion_model):
            warn(f"it only works with a {self.BASE} checkpoint, so it was left out")
            return False
        if self.strength == 0:
            return False
        if unit is not None and getattr(unit.control_mode, "value", unit.control_mode) != "Balanced":
            warn("Control Mode does not apply to this model; use Control Weight")
        return True


class UnionPatcher(PlusPatcher):
    # pixels per latent pixel; whether the VAE takes RGBA; whether a missing part is a gray picture or zeros
    SCALE = 8
    RGBA = False
    GRAY_BLANK = False

    def __init__(self, path):
        super().__init__(path)
        self._last = None

    @staticmethod
    def build(state_dict, metadata):
        """(model class, its arguments, name for the log) of a file; may change the keys of state_dict."""
        raise NotImplementedError

    def takes_inpaint(self, branch) -> bool:
        return True

    def register(self, unet, run) -> None:
        raise NotImplementedError

    def runs(self, unet) -> list:
        raise NotImplementedError

    def new_run(self, *args):
        raise NotImplementedError

    def encode(self, sd_model, image: torch.Tensor) -> torch.Tensor:
        """[N, 3, H, W] in 0..1 to latents. Not through encode_first_stage: with references on, that would also keep
        the control image as a picture to edit."""
        vae, image = sd_model.forge_objects.vae, image.clamp(0, 1)
        if self.RGBA:
            image = torch.cat([image, torch.ones_like(image[:, :1])], dim=1)
        return vae.first_stage_model.process_in(vae.encode(image.movedim(1, -1))).float().cpu()

    def hint(self, sd_model, cond, height, width) -> Hint:
        """height, width: of the latent. Forge's inpaint preprocessors mark the pixels to make again with -1; any
        other picture is a control image."""
        cond = same_images(cond.float().cpu())
        key = (height, width)
        if self._last is None or self._last[0] != key or not torch.equal(self._last[1], cond):
            self._last = key, cond, self._hint(sd_model, cond, height, width)
        # a copy: merging two units changes it
        return Hint(**vars(self._last[2]))

    def _hint(self, sd_model, cond, height, width):
        size = height * self.SCALE, width * self.SCALE
        blank = self.encode(sd_model, torch.full((1, 3, *size), 0.5)) if self.GRAY_BLANK else None
        remake = (cond[:, :1] < -0.5).float()
        if not remake.any():
            return Hint(control=self.encode(sd_model, fit(cond, *size)), blank=blank)
        remake = (fit(remake, *size, "bilinear") >= 0.5).float()
        # mid-gray, the VAE's zero, where the picture is made again
        source = self.encode(sd_model, fit(cond.clamp(0, 1), *size) * (1 - remake) + 0.5 * remake)
        return Hint(keep=1 - fit(remake, height, width, "nearest"), source=source, blank=blank)

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        if params.preprocessor.name in inpaint.NAMES:
            params.preprocessor = inpaint.FlowInpaintOnly(params.preprocessor, self.encode)

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        warn, unit = self.warner(process), kwargs.get("unit")
        if not self.usable(process, unit, warn):
            return
        sd_model = process.sd_model
        unet = sd_model.forge_objects.unet
        latent = kwargs.get("x")
        height, width = latent.shape[-2:] if latent is not None else (s // self.SCALE for s in cond.shape[-2:])

        patcher = loading.cached(self.path, unet.model.computation_dtype, self.build)
        hint = self.hint(sd_model, cond, height, width)
        if hint.source is None and unit is not None and unit.module.startswith("inpaint"):
            warn("the inpainting unit has no mask, so it was left out")
            return
        if not self.takes_inpaint(patcher.model):
            if hint.control is None:
                warn("this version of the ControlNet has no inpainting, so it was left out")
                return
            hint.inpaint_channels = False
        region = None if mask is None else fit(same_images(mask[:, :1].float().cpu()), height, width, "bilinear")

        run = self.new_run(patcher.model, hint, self.strength, self.start_percent, self.end_percent, region,
                           sigma_range(unet.model.predictor), warn)
        if any(other.merge(run) for other in self.runs(unet)):
            return
        unet = unet.clone()
        self.register(unet, run)
        if patcher not in unet.extra_model_patchers_during_sampling:
            unet.add_extra_model_patcher_during_sampling(patcher)
        sd_model.forge_objects.unet = unet
