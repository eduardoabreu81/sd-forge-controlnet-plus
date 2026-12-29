"""Z-Image Fun ControlNet (Union and Tile): the control branch.

Ported from ComfyUI comfy/ldm/lumina/controlnet.py (ZImage_Control) and comfy_extras/nodes_model_patch.py
(z_image_convert), on Forge Neo's own Z-Image block.
"""

import re

import torch
import torch.nn as nn
from backend.nn.lumina import JointTransformerBlock

LATENT_CHANNELS = 16
EMBEDDER = "control_all_x_embedder.2-1.weight"


class ControlBlock(JointTransformerBlock):
    def __init__(self, index, dim, heads):
        super().__init__(index, dim, heads, heads, 256, 8.0 / 3.0, 1e-5, True, z_image_modulation=True)
        if index == 0:
            self.before_proj = nn.Linear(dim, dim)
        self.after_proj = nn.Linear(dim, dim)

    def step(self, stream, x, pe, vec):
        """(what to add to the base block's output, the stream). x: the first base block's input."""
        if self.layer_id == 0:
            stream = self.before_proj(stream) + x
        stream = self.forward(stream, None, pe, vec)
        return self.after_proj(stream), stream


class ZImageControlBranch(nn.Module):
    """refiner_control: the two blocks before the main ones get control too (2.0 and later). legacy: version 2.0 was
    trained with the main control blocks in their place."""

    def __init__(self, dim=3840, heads=30, num_layers=15, channels=33, refiner_control=True, legacy=False):
        super().__init__()
        self.dim, self.channels = dim, channels
        self.refiner_control, self.legacy = refiner_control, legacy
        self.control_all_x_embedder = nn.ModuleDict({"2-1": nn.Linear(4 * channels, dim)})
        self.control_layers = nn.ModuleList(ControlBlock(i, dim, heads) for i in range(num_layers))
        self.control_noise_refiner = nn.ModuleList(
            ControlBlock(i, dim, heads) if refiner_control
            else JointTransformerBlock(i, dim, heads, heads, 256, 8.0 / 3.0, 1e-5, True, z_image_modulation=True)
            for i in range(2))

    def embed(self, hint, pe, vec):
        b, c, h, w = hint.shape
        stream = hint.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)
        stream = self.control_all_x_embedder["2-1"](stream)
        if not self.refiner_control:
            for layer in self.control_noise_refiner:
                stream = layer(stream, None, pe, vec)
        return stream

    def refiner_step(self, index, stream, x, pe, vec):
        """(what to add, or None; the stream) after the base model's refiner block."""
        if not self.refiner_control:
            return None, stream
        if not self.legacy:
            return self.control_noise_refiner[index].step(stream, x, pe, vec)
        if index == 0:
            return self.control_layers[0].step(stream, x, pe, vec)
        first = None
        for layer in self.control_layers[1:]:
            skip, stream = layer.step(stream, x, pe, vec)
            first = skip if first is None else first
        return first, stream


def is_control_branch(keys) -> bool:
    return EMBEDDER in keys


def convert(state_dict: dict) -> None:
    """The file's names to those of Forge's block, in place: q, k and v become one layer."""
    for key in [k for k in state_dict if k.endswith(".attention.to_q.weight")]:
        base = key.removesuffix("to_q.weight")
        if f"{base}to_q.comfy_quant" in state_dict:
            raise ValueError("this ControlNet was quantized with separate q, k and v layers, which is not supported")
        state_dict[f"{base}qkv.weight"] = torch.cat([state_dict.pop(f"{base}to_{n}.weight") for n in "qkv"])
    for key in list(state_dict):
        new = (key.replace(".attention.to_out.0.", ".attention.out.").replace(".attention.norm_k.", ".attention.k_norm.")
               .replace(".attention.norm_q.", ".attention.q_norm."))
        if new != key:
            state_dict[new] = state_dict.pop(key)


def config_from(state_dict: dict) -> dict:
    """The ZImageControlBranch arguments of a converted checkpoint."""
    dim, embedded = state_dict[EMBEDDER].shape
    if embedded not in (4 * LATENT_CHANNELS, 4 * (2 * LATENT_CHANNELS + 1)):
        raise ValueError(f"this ControlNet takes {embedded // 4} control channels, which is not supported")
    layers = {int(m[1]) for k in state_dict if (m := re.match(r"control_layers\.(\d+)\.after_proj\.weight$", k))}
    if not layers or layers != set(range(len(layers))):
        raise ValueError("this ControlNet file is incomplete: control blocks are missing")
    refiner = state_dict.get("control_noise_refiner.0.after_proj.weight")
    return dict(dim=dim, heads=dim // state_dict["control_layers.0.attention.q_norm.weight"].shape[0],
                num_layers=len(layers), channels=embedded // 4, refiner_control=refiner is not None,
                legacy=refiner is not None and not bool(refiner.count_nonzero()))
