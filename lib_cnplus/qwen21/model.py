"""Qwen-Image 2.1 Fun ControlNet Union: the control branch.

Ported from ComfyUI comfy/ldm/qwen_image21/model.py (QwenImage21FunControl), on Forge Neo's own Qwen-Image 2.1 block.
The branch is a stream of copies of the base model's blocks: it starts from the hidden state the first base block
receives plus the embedded control image, and each control block adds its output to one base block.
"""

import re

import torch
import torch.nn as nn
from backend.nn.qwen21 import QwenImage21TransformerBlock

LATENT_CHANNELS = 64
# control latent (64) | keep mask (1) | masked image latent (64)
CONTROL_IN_DIM = 2 * LATENT_CHANNELS + 1


class ControlBlock(QwenImage21TransformerBlock):
    def __init__(self, dim, heads, head_dim, mlp_ratio, fused_mlp, first):
        super().__init__(dim, heads, head_dim, mlp_ratio=mlp_ratio, fused_mlp=fused_mlp)
        if first:
            self.before_proj = nn.Linear(dim, dim)
        self.after_proj = nn.Linear(dim, dim)


class QwenImage21ControlBranch(nn.Module):
    def __init__(self, num_blocks=16, inner_dim=4096, head_dim=128, mlp_ratio=3, fused_mlp=False):
        super().__init__()
        self.control_img_in = nn.Linear(CONTROL_IN_DIM, inner_dim)
        self.control_blocks = nn.ModuleList(
            ControlBlock(inner_dim, inner_dim // head_dim, head_dim, mlp_ratio, fused_mlp, first=i == 0)
            for i in range(num_blocks)
        )

    def init_stream(self, x: torch.Tensor, control: torch.Tensor, prefix_len: int) -> torch.Tensor:
        """x: the first base block's input (text, references, image); control: [1 or batch, image tokens, 129]. Only
        the rows of the image being made get the control; the text and reference rows stay zero."""
        joint = torch.zeros_like(x)
        joint[:, prefix_len:] = self.control_img_in(control)
        return self.control_blocks[0].before_proj(joint) + x

    def step(self, index, stream, mod, pe, attn_fn, prefix_len, transformer_options):
        block = self.control_blocks[index]
        stream = block(stream, mod, pe, attn_fn, prefix_len, transformer_options)
        return stream, block.after_proj(stream)


def is_control_branch(keys) -> bool:
    return "control_img_in.weight" in keys and "control_blocks.0.img_mlp.out.weight" in keys


def config_from(shapes: dict) -> dict:
    """The QwenImage21ControlBranch arguments of a checkpoint, from its tensor shapes."""
    inner_dim, control_in = shapes["control_img_in.weight"]
    if control_in != CONTROL_IN_DIM:
        raise ValueError(f"this ControlNet takes {control_in} control channels; {CONTROL_IN_DIM} are supported")
    fused = "control_blocks.0.img_mlp.gate_up.weight" in shapes
    hidden = (shapes["control_blocks.0.img_mlp.gate_up.weight"][0] // 2 if fused
              else shapes["control_blocks.0.img_mlp.proj.weight"][0])
    blocks = {int(m[1]) for k in shapes if (m := re.match(r"control_blocks\.(\d+)\.after_proj\.weight$", k))}
    if blocks != set(range(len(blocks))):
        raise ValueError("this ControlNet file is incomplete: control blocks are missing")
    return dict(num_blocks=len(blocks), inner_dim=inner_dim, head_dim=shapes["control_blocks.0.attn.norm_q.weight"][0],
                mlp_ratio=hidden // inner_dim, fused_mlp=fused)
