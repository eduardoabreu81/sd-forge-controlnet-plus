"""Qwen-Image 2.1 Fun ControlNet Union as a control model of Forge Neo's own ControlNet units."""

import torch
import torch.nn.functional as F
from modules_forge.supported_controlnet import ControlModelPatcher

from .. import loading
from .model import QwenImage21ControlBranch, config_from, is_control_branch
from .patch import ControlPatch, build_hint, registered

NAME = "Qwen-Image 2.1 ControlNet"
# pixels per latent pixel
SCALE = 16


def native() -> bool:
    """Forge Neo has this ControlNet itself (its Qwen-Image 2.1 follows ComfyUI's names)."""
    from backend.nn import qwen21

    return hasattr(qwen21, "QwenImage21FunControl")


def _build(state_dict, metadata):
    shapes = {k: tuple(v.shape) for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
    return QwenImage21ControlBranch, config_from(shapes), NAME


def _fit(image: torch.Tensor, height: int, width: int, mode="bicubic") -> torch.Tensor:
    if image.shape[-2:] == (height, width):
        return image
    options = {} if mode == "nearest" else {"align_corners": False, "antialias": True}
    return F.interpolate(image, size=(height, width), mode=mode, **options)


def _encode(sd_model, image: torch.Tensor) -> torch.Tensor:
    """[N, 3, H, W] in 0..1 to latents. Not through encode_first_stage: with references on, that would also keep the
    control image as a picture to edit."""
    vae = sd_model.forge_objects.vae
    # this VAE takes RGBA
    rgba = torch.cat([image.clamp(0, 1), torch.ones_like(image[:, :1])], dim=1)
    return vae.first_stage_model.process_in(vae.encode(rgba.movedim(1, -1))).float().cpu()


def _same_images(images: torch.Tensor) -> torch.Tensor:
    """A batch made from a single control image goes in once."""
    return images[:1] if images.shape[0] > 1 and bool((images == images[:1]).all()) else images


class QwenImage21ControlPatcher(ControlModelPatcher):
    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        if not is_control_branch(state_dict) or native():
            return None
        return QwenImage21ControlPatcher(ckpt_path)

    def __init__(self, path):
        super().__init__()
        self.path = path
        self._last = None

    def hint(self, sd_model, cond, height, width):
        """(hint, whether it is an inpainting one). Forge's inpaint preprocessors mark the pixels to make again
        with -1; any other picture is a control image."""
        cond = _same_images(cond.float().cpu())
        if self._last is not None:
            last_cond, size, result = self._last
            if size == (height, width) and last_cond.shape == cond.shape and torch.equal(last_cond, cond):
                return result
        remake = (cond[:, :1] < -0.5).float()
        inpaint = bool(remake.any())
        if inpaint:
            remake = (_fit(remake, height * SCALE, width * SCALE, "bilinear") >= 0.5).float()
            image = _fit(cond.clamp(0, 1), height * SCALE, width * SCALE)
            # mid-gray, the VAE's zero, where the picture is made again
            source = _encode(sd_model, image * (1 - remake) + 0.5 * remake)
            result = build_hint(None, 1 - _fit(remake, height, width, "nearest"), source), True
        else:
            result = build_hint(_encode(sd_model, _fit(cond, height * SCALE, width * SCALE)), None, None), False
        self._last = cond, (height, width), result
        return result

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        def warn(message):
            print(f"[ControlNet Plus] {NAME}: {message}")
            process.comment(f"{NAME}: {message}.")

        sd_model = process.sd_model
        unet = sd_model.forge_objects.unet
        if type(unet.model.diffusion_model).__name__ != "QwenImage21Transformer2DModel":
            warn("it only works with a Qwen-Image 2.1 checkpoint, so it was left out")
            return
        if self.strength == 0:
            return
        unit = kwargs.get("unit")
        if unit is not None and getattr(unit.control_mode, "value", unit.control_mode) != "Balanced":
            warn("Control Mode does not apply to this model; use Control Weight")

        latent = kwargs.get("x")
        height, width = latent.shape[-2:] if latent is not None else (s // SCALE for s in cond.shape[-2:])
        hint, inpaint = self.hint(sd_model, cond, height, width)
        region = None if mask is None else _fit(_same_images(mask[:, :1].float().cpu()), height, width, "bilinear")

        patcher = loading.cached(self.path, unet.model.computation_dtype, _build)
        predictor = unet.model.predictor

        def sigma_range(start, end):
            return (float("inf") if start <= 0 else float(predictor.percent_to_sigma(start)),
                    float(predictor.percent_to_sigma(end)))

        patch = ControlPatch(patcher.model, hint, self.strength, self.start_percent, self.end_percent, region,
                             sigma_range, warn, inpaint)
        if any(other.merge(patch) for other in registered(unet)):
            return
        unet = unet.clone()
        patch.register(unet)
        if patcher not in unet.extra_model_patchers_during_sampling:
            unet.add_extra_model_patcher_during_sampling(patcher)
        sd_model.forge_objects.unet = unet
