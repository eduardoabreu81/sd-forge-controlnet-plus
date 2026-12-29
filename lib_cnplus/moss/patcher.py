"""MOSS-Image control LoRAs in ai-toolkit's edit format (pose, depth, canny, lineart, scribble, normal,
segmentation by thedeoxen). Follows ComfyUI's TextEncodeMOSSImageEdit with edit format "ai-toolkit"."""

import re

import torch
from backend import memory_management
from backend.args import dynamic_args

from ..reference import ReferenceLoraPatcher, shrink
from ..unit import fit

METHOD = "index_timestep_zero_isolated"
LAYER = re.compile(r"(?:diffusion_model|transformer)\.layers\.\d+\.proj\.(?:q|k|v|o|qkv|ffn_down|ffn_up_gate)\.")


class MossControlLora(ReferenceLoraPatcher):
    NAME = "MOSS-Image control LoRA"
    BASE = "MOSS-Image"

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        return MossControlLora(ckpt_path) if any(LAYER.match(k) for k in state_dict) else None

    def fits(self, model):
        return type(model).__name__ == "MOSSImage"

    @classmethod
    def missing(cls, sd_model):
        if not sd_model.has_vision:
            return ('set Settings > Stable Diffusion > "[Moss-Image] Reference Method" to ai-toolkit: with Disable, '
                    "Forge Neo loads the text encoder without its vision part, which reads the control image")
        return None

    @classmethod
    def _more(cls, sd_model):
        """ImageStitch's pictures, after the control image. The img2img picture stays an img2img picture."""
        sd_model.ini_latent = None
        return list(sd_model.ref_latents)

    @classmethod
    def encode_prompt(cls, sd_model, prompt, images):
        memory_management.load_model_gpu(sd_model.forge_objects.clip.patcher)
        seen = [shrink(image, 384 * 384).movedim(1, -1) for image in images]
        seen += [sd_model.encode_vision(image)[0] for image in cls._more(sd_model)]
        # the negative prompt sees them too
        return sd_model.text_processing_engine_qwen(prompt, images=seen)

    @classmethod
    def encode_control(cls, sd_model, image, height, width):
        vae = sd_model.forge_objects.vae
        latent = vae.first_stage_model.process_in(vae.encode(fit(image, height * 16, width * 16).movedim(1, -1)))
        channels = sd_model.model_config.latent_format.latent_channels
        return torch.nn.functional.pad(latent, (0, 0, 0, 0, 0, channels - latent.shape[1]))

    @classmethod
    def set_latents(cls, sd_model, latents):
        more = [sd_model.encode_vision(image)[1] for image in cls._more(sd_model)]
        dynamic_args.ref_latents = [*latents, *more]
        dynamic_args.moss_reference_method = METHOD
        # made with the LoRA's weights, so it cannot be the one of the generation before
        dynamic_args.moss_ref_kv = None
