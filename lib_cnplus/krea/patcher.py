"""Krea 2 control LoRAs."""

import re

import torch
from backend import memory_management
from backend.args import dynamic_args

from .. import hooks, lora
from ..reference import ReferenceLoraPatcher, shrink
from ..unit import PlusPatcher, fit, same_images, sigma_range
from .forward import KreaRun, attach, reference_memory

EDIT_LAYER = re.compile(r"(?:diffusion_model|transformer)\.blocks\.\d+\.attn\.w[qkvo]\.lora_(?:A|down)\.")
INPUT = re.compile(r"(?:(?:model\.)?diffusion_model\.|transformer\.)?first\.weight$")
CONTROL_LAYER = re.compile(r"(?:(?:model\.)?diffusion_model\.|transformer\.)?(blocks\.\d+\.(?:attn|mlp)\.\w+)\."
                           r"(A|B|lora_A\.weight|lora_B\.weight)$")


def input_layer(tensors) -> str | None:
    """The key of the wider input layer a channel-by-channel control brings, if the file has one."""
    return next((k for k in tensors if INPUT.match(k)), None)


def is_krea(model) -> bool:
    return type(model).__name__ == "SingleStreamDiT"


def encode_picture(sd_model, image, height, width):
    """[1, 3, H, W] in 0..1 to [1, 16, height, width]."""
    vae = sd_model.forge_objects.vae
    latent = vae.encode(fit(image, height * 8, width * 8).movedim(1, -1))
    # a video VAE: [1, 16, 1, h, w]
    return vae.first_stage_model.process_in(latent).squeeze(2)


class Pictures(str):
    """The mark of a picture in the prompt; Forge repeats it by multiplying it, and ai-toolkit numbers the pictures."""

    def __mul__(self, count):
        return "".join(f"Picture {i + 1}: {self}" for i in range(count))


class KreaPoseLora(ReferenceLoraPatcher):
    """Krea 2 control LoRAs in ai-toolkit's edit format, trained with its kv_cache option (OpenPose by thedeoxen)."""

    NAME = "Krea 2 control LoRA"
    BASE = "Krea 2"

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        if input_layer(state_dict) or not any(EDIT_LAYER.match(k) for k in state_dict):
            return None
        return KreaPoseLora(ckpt_path)

    def fits(self, model):
        return is_krea(model)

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
        return encode_picture(sd_model, image, height, width)

    @classmethod
    def set_latents(cls, sd_model, latents):
        # the control goes with the run; Forge's own references are another format
        sd_model.ini_latent = None
        dynamic_args.ref_latents = []

    def patch(self, unet, latent):
        unet, found = super().patch(unet, latent)
        model = unet.model.diffusion_model
        attach(model)
        hooks.add_run(unet, KreaRun(reference=latent))
        unet.add_extra_preserved_memory_during_sampling(reference_memory(model, latent))
        return unet, found


class KreaDepthLora(PlusPatcher):
    """Krea 2 control LoRAs with a wider input layer (Krea-2-controlnet's depth by Patil): the control latent is
    joined to the noisy one channel by channel. As with its author's code, the weight is the LoRA's and the input
    layer is used whole; the starting and ending steps are the input layer's."""

    NAME = "Krea 2 depth ControlNet"
    BASE = "Krea 2"

    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        if not input_layer(state_dict) or not any(CONTROL_LAYER.match(k) for k in state_dict):
            return None
        return KreaDepthLora(ckpt_path)

    def fits(self, model):
        return is_krea(model)

    @staticmethod
    def split(tensors):
        """(the LoRA with the names Forge knows, the input layer's weight, its bias)."""
        key = input_layer(tensors)
        names = {"A": "lora_A.weight", "B": "lora_B.weight"}
        layers = {f"diffusion_model.{m[1]}.{names.get(m[2], m[2])}": v
                  for k, v in tensors.items() if (m := CONTROL_LAYER.match(k))}
        return layers, tensors[key], tensors[key.removesuffix("weight") + "bias"]

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        warn = self.warner(process)
        if not self.usable(process, kwargs.get("unit"), warn):
            return
        if mask is not None:
            warn("a mask does not limit this ControlNet")
        sd_model = process.sd_model
        unet = sd_model.forge_objects.unet
        model = unet.model.diffusion_model
        layers, weight, bias = self.split(lora.read(self.path))
        expected = 2 * model.channels * model.patch ** 2
        if weight.shape[1] != expected:
            warn(f"its input layer takes {weight.shape[1]} values and this model needs {expected}, so it was left out")
            return

        height, width = kwargs["x"].shape[-2:]
        images = same_images(cond.float().cpu()).clamp(0, 1)
        # one at a time: to this VAE, a batch would be the frames of a video
        latent = torch.cat([encode_picture(sd_model, image[None], height, width) for image in images])

        unet, found = lora.apply(unet, layers, self.path, self.strength)
        if not found:
            warn("the LoRA has no layer of this model, so it changes nothing")
        ask, start, end = sigma_range(unet.model.predictor), self.start_percent, self.end_percent

        def in_range(sigma):
            first, last = ask(start, end)
            return last <= sigma <= first

        attach(model)
        hooks.add_run(unet, KreaRun(projection=(weight, bias, latent), in_range=in_range))
        sd_model.forge_objects.unet = unet
