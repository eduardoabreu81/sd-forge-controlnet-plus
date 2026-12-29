"""Krea 2 control LoRAs."""

import re

from backend import memory_management
from backend.args import dynamic_args

from .. import hooks
from ..reference import ReferenceLoraPatcher, shrink
from ..unit import fit
from .forward import KreaRun, attach

EDIT_LAYER = re.compile(r"(?:diffusion_model|transformer)\.blocks\.\d+\.attn\.w[qkvo]\.lora_(?:A|down)\.")


class Pictures(str):
    """The mark of a picture in the prompt; Forge repeats it by multiplying it, and ai-toolkit numbers the pictures."""

    def __mul__(self, count):
        return "".join(f"Picture {i + 1}: {self}" for i in range(count))


class KreaPoseLora(ReferenceLoraPatcher):
    """Krea 2 control LoRAs in ai-toolkit's edit format (OpenPose by thedeoxen)."""

    NAME = "Krea 2 control LoRA"
    BASE = "Krea 2"

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        return KreaPoseLora(ckpt_path) if any(EDIT_LAYER.match(k) for k in state_dict) else None

    def fits(self, model):
        return type(model).__name__ == "SingleStreamDiT"

    @classmethod
    def missing(cls, sd_model):
        encoder = sd_model.text_processing_engine_qwen.text_encoder.transformer
        if getattr(encoder, "visual", None) is None:
            return "this text encoder file has no vision part, which reads the control image"
        return None

    @classmethod
    def encode_prompt(cls, sd_model, prompt, images):
        memory_management.load_model_gpu(sd_model.forge_objects.clip.patcher)
        sd_model.ini_latent = None
        engine = sd_model.text_processing_engine_qwen
        mark = engine.vision_block
        engine.vision_block = Pictures(mark)
        try:
            return engine(prompt, images=[shrink(image, 384 * 384).movedim(1, -1) for image in images])
        finally:
            engine.vision_block = mark

    @classmethod
    def encode_control(cls, sd_model, image, height, width):
        vae = sd_model.forge_objects.vae
        latent = vae.encode(fit(image, height * 8, width * 8).movedim(1, -1))
        # a video VAE: [1, 16, 1, h, w]
        return vae.first_stage_model.process_in(latent).squeeze(2)

    @classmethod
    def set_latents(cls, sd_model, latents):
        # the control goes with the run; Forge's own references are another format
        sd_model.ini_latent = None
        dynamic_args.ref_latents = []

    def patch(self, unet, latent):
        unet, found = super().patch(unet, latent)
        attach(unet.model.diffusion_model)
        hooks.add_run(unet, KreaRun(reference=latent))
        return unet, found
