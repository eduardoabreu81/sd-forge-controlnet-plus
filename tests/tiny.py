"""Small models with random weights, and the ModelPatcher around one, for the tests."""

import types

import forge_env  # noqa: F401
import torch
from backend.operations import using_forge_operations
from backend.patcher.base import ModelPatcher
from backend.patcher.unet import UnetPatcher

# more threads only get in each other's way on models this small
torch.set_num_threads(4)


class Ops:
    """ComfyUI's operations, for its reference classes."""

    @staticmethod
    def Linear(a, b, bias=True, dtype=None, device=None):
        return torch.nn.Linear(a, b, bias=bias)


def fill(module, seed, scale=0.15):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * scale)
    return module.eval().requires_grad_(False)


def build(cls, *args, seed=0, scale=0.15, **kwargs):
    with using_forge_operations(dtype=torch.float32, device=torch.device("cpu"), sd_dtype=torch.float16):
        return fill(cls(*args, **kwargs), seed, scale)


def patcher_for(model, repo=""):
    model.config = getattr(model, "config", {})  # Forge's loader sets it
    holder = torch.nn.Module()
    holder.diffusion_model = model
    holder.config = types.SimpleNamespace(huggingface_repo=repo)
    unet = UnetPatcher.__new__(UnetPatcher)
    ModelPatcher.__init__(unet, holder, torch.device("cpu"), torch.device("cpu"))
    unet.controlnet_linked_list = None
    unet.extra_preserved_memory_during_sampling = 0
    unet.extra_model_patchers_during_sampling = []
    unet.extra_concat_condition = None
    return unet
