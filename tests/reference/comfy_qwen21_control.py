# From ComfyUI (https://github.com/Comfy-Org/ComfyUI, commit cf82f2ac9899a04303c1b7cdbbfb17e5c74d0733,
# comfy/ldm/qwen_image21/model.py, GNU General Public License v3.0), unmodified below the imports. Only the tests use
# it. The block it builds on is Forge Neo's port of the same ComfyUI block, given ComfyUI's constructor.

import torch
import torch.nn as nn
from backend.nn.qwen21 import QwenImage21TransformerBlock as ForgeBlock


class QwenImage21TransformerBlock(ForgeBlock):
    def __init__(self, dim, heads, head_dim, mlp_ratio, eps, fused_mlp, dtype=None, device=None, operations=None):
        super().__init__(dim, heads, head_dim, mlp_ratio, eps, fused_mlp)


class QwenImage21FunControlBlock(QwenImage21TransformerBlock):
    def __init__(self, dim, num_attention_heads, attention_head_dim, mlp_ratio=3, eps=1e-6, fused_mlp=True, first=False, dtype=None, device=None, operations=None):
        super().__init__(dim, num_attention_heads, attention_head_dim, mlp_ratio, eps, fused_mlp, dtype=dtype, device=device, operations=operations)
        if first:
            self.before_proj = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.after_proj = operations.Linear(dim, dim, dtype=dtype, device=device)


class QwenImage21FunControl(nn.Module):
    # VACE-style branch: a stream of block copies started from the embedded joint sequence, each skip added after one base block
    def __init__(self, num_blocks=16, control_in_dim=129, inner_dim=4096, attention_head_dim=128, mlp_ratio=3, eps=1e-6, fused_mlp=True, dtype=None, device=None, operations=None):
        super().__init__()
        self.control_img_in = operations.Linear(control_in_dim, inner_dim, dtype=dtype, device=device)
        self.control_blocks = nn.ModuleList([
            QwenImage21FunControlBlock(inner_dim, inner_dim // attention_head_dim, attention_head_dim, mlp_ratio, eps, fused_mlp, first=i == 0, dtype=dtype, device=device, operations=operations)
            for i in range(num_blocks)
        ])

    def init_stream(self, x, control, prefix_len):
        # control latents fill the rows of every target, text and reference rows stay zero
        joint = torch.zeros_like(x)
        control = self.control_img_in(control)
        joint[:, prefix_len:] = control.repeat(1, (x.shape[1] - prefix_len) // control.shape[1], 1)
        return self.control_blocks[0].before_proj(joint) + x

    def step(self, index, c, mod, pe, attn_fn, prefix_len, transformer_options={}):
        block = self.control_blocks[index]
        c = block(c, mod, pe, attn_fn, prefix_len, transformer_options)
        return c, block.after_proj(c)
