"""Forge's inpaint_only preprocessors for flow models.

Forge's own keep the picture outside the mask by mixing it back at every step, with the noise of SD models, and hand
the VAE three channels, which Qwen-Image 2.1's does not take. While a unit uses a ControlNet of this extension, its
preprocessor is replaced with this one for that generation; everything else is still Forge's.
"""

import torch
import torch.nn.functional as F

NAMES = ("inpaint_only", "inpaint_only+lama")


class FlowInpaintOnly:
    def __init__(self, preprocessor, encode):
        self._preprocessor = preprocessor
        self._encode = encode

    def __getattr__(self, name):
        return getattr(self._preprocessor, name)

    @torch.inference_mode()
    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        if mask is None:
            return cond, None
        mask = mask.round()
        latent = self._encode(process.sd_model, cond)
        height, width = latent.shape[-2:]
        # a latent pixel is made again when any of its pixels is
        remake = F.interpolate(mask.float(), size=(height * 8, width * 8), mode="bilinear").round()
        remake = F.max_pool2d(remake, 8).round()

        def before(model, cond, uncond, x, sigma, model_options):
            noisy = model.predictor.noise_scaling(sigma.to(x), torch.randn_like(x), latent.to(x))
            keep = 1 - remake.to(x)
            return model, cond, uncond, x * remake.to(x) + noisy * keep, sigma, model_options

        def after(args):
            denoised = args["denoised"]
            return denoised * remake.to(denoised) + latent.to(denoised) * (1 - remake.to(denoised))

        unet = process.sd_model.forge_objects.unet.clone()
        unet.add_sampler_pre_cfg_function(before)
        unet.set_model_sampler_post_cfg_function(after)
        process.sd_model.forge_objects.unet = unet

        # Forge's preprocessor pastes the picture back with these when the images are done
        self._preprocessor.image, self._preprocessor.mask, self._preprocessor.latent = cond, mask, latent
        return cond * (1 - mask) - mask, None

    def process_after_every_sampling(self, process, params, result, *args, **kwargs):
        """Forge's preprocessor pastes the picture back outside the mask; Qwen-Image 2.1's pictures have an alpha."""
        picture = self._preprocessor.image
        if picture is not None and any(image.shape[0] == 4 for image in result.images) and picture.shape[1] == 3:
            self._preprocessor.image = torch.cat([picture, torch.ones_like(picture[:, :1])], dim=1)
        self._preprocessor.process_after_every_sampling(process, params, result, *args, **kwargs)
