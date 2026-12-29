"""Forge Neo's Krea 2 forward with a control picture, in the two ways the control LoRAs were trained with:

references: clean latents on their own position grids, as step 0, that see only each other; the picture and the prompt
see them in every block's attention (ai-toolkit's edit format with its kv_cache option, as the pose LoRA was trained;
ported from ostris/comfyui-krea2-ostris-edit, _precompute_ref_kv and _forward_with_cached_refs). They are the same at
every step, so they go through the blocks once per sampling pass. Letting them see the noisy picture, which is the
format without that option, covers the result with dark spots. Forge's own edit mode is a third format.

projections: the control latent joined to the noisy one channel by channel, through a wider input layer
(Krea-2-controlnet's depth).
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from backend.attention import attention_function
from backend.nn.flux import timestep_embedding
from backend.operations import repeat_kv_for_gqa
from backend.quant_ops import ck
from backend.utils import pad_to_patch_size
from einops import rearrange

from .. import hooks


@dataclass
class KreaRun:
    """What one unit adds to one sampling pass. projection: (weight, bias, latent), used while in_range(sigma)."""

    reference: torch.Tensor | None = None
    projection: tuple | None = None
    in_range: object = field(default=lambda sigma: True)
    # on the first run with a reference: every block's keys and values of the references, once they are computed
    seen: list | None = None


def attach(model) -> None:
    """The control forward on this model only, and only for the generations that carry runs; for the others, whatever
    the model's class does, Forge's own or another extension's."""
    if "_controlnet_plus" in model.__dict__:
        return

    def forward(x, timesteps, context, attention_mask=None, transformer_options={}, **kwargs):
        runs = transformer_options.get(hooks.KEY)
        if runs:
            return control_forward(model, x, timesteps, context, transformer_options, runs)
        return type(model).forward(model, x, timesteps, context, attention_mask=attention_mask,
                                   transformer_options=transformer_options, **kwargs)

    model._controlnet_plus = True
    model.forward = forward


def _tokens(x, patch):
    return rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)


def _batch(latent, x):
    """One latent per picture: Forge joins the prompt and the negative prompt into one batch."""
    latent = latent.to(device=x.device, dtype=x.dtype)
    if x.shape[0] % latent.shape[0]:
        latent = latent[:1]
    return latent.repeat(x.shape[0] // latent.shape[0], 1, 1, 1)


def _positions(frame, height, width, batch, device):
    ids = torch.zeros(height, width, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = torch.arange(height, device=device, dtype=torch.float32)[:, None]
    ids[..., 2] = torch.arange(width, device=device, dtype=torch.float32)[None, :]
    return ids.reshape(1, height * width, 3).repeat(batch, 1, 1)


def _project(model, x, runs, sigma):
    """The picture's tokens after the input layer."""
    tokens = _tokens(x, model.patch)
    active = [run.projection for run in runs if run.projection is not None and run.in_range(sigma)]
    if not active:
        return model.first(tokens)
    out = 0
    for weight, bias, latent in active:
        control = _tokens(pad_to_patch_size(_batch(latent, x), (model.patch, model.patch)), model.patch)
        joined = torch.cat((tokens, control), dim=-1)
        out = out + F.linear(joined, weight.to(joined), bias.to(joined))
    return out / len(active)


def _attention(attn, x, freqs, transformer_options, keep=None, seen=None):
    """Forge's Attention.forward. keep: a list that gets the keys and values; seen: more of them to attend to."""
    q, k, v, gate = attn.wq(x), attn.wk(x), attn.wv(x), attn.gate(x)
    q = q.unflatten(-1, (attn.heads, attn.headdim))
    k = k.unflatten(-1, (attn.kvheads, attn.headdim))
    v = v.unflatten(-1, (attn.kvheads, attn.headdim)).transpose(1, 2)
    qnorm, knorm = attn.qknorm.qnorm, attn.qknorm.knorm
    q, k = ck.rms_rope_(q, k, freqs.transpose(1, 2), qnorm.fp32_weight(q), knorm.fp32_weight(k), qnorm.eps)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    if keep is not None:
        keep.append((k, v))
    if seen is not None:
        # one set for every picture of the batch
        more_k, more_v = (s.to(k).expand(k.shape[0], -1, -1, -1) for s in seen)
        k, v = torch.cat((k, more_k), dim=2), torch.cat((v, more_v), dim=2)
    k, v = repeat_kv_for_gqa(k, v, attn.heads, 1)
    out = attention_function(q, k, v, attn.heads, mask=None, skip_reshape=True, transformer_options=transformer_options)
    return attn.wo(out * torch.sigmoid(gate))


def _block(block, x, vec, freqs, transformer_options, **attention):
    """Forge's SingleStreamBlock.forward, with what _attention takes."""
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    x.addcmul_(pregate, _attention(block.attn, block.prenorm.modulated(x, prescale, preshift), freqs,
                                   transformer_options, **attention))
    x.addcmul_(postgate, block.mlp(block.postnorm.modulated(x, postscale, postshift)))
    return x


def reference_memory(model, latent) -> int:
    """Bytes that the keys and values of one reference take while sampling, at 16 bits a number."""
    tokens = -(-latent.shape[-2] // model.patch) * -(-latent.shape[-1] // model.patch)
    return sum(4 * tokens * block.attn.kvheads * block.attn.headdim for block in model.blocks)


def release(unet) -> None:
    """After sampling: Forge keeps the unet until the next generation, and the VAE needs the VRAM now."""
    for run in hooks.runs(unet):
        if isinstance(run, KreaRun):
            run.seen = None


def _see(model, x, runs, embed, transformer_options):
    """Every block's keys and values of the references."""
    if runs[0].seen is None:
        latents = [pad_to_patch_size(run.reference[:1].to(x), (model.patch, model.patch)) for run in runs]
        freqs = model.pe_embedder(torch.cat([_positions(i + 1, r.shape[-2] // model.patch, r.shape[-1] // model.patch, 1,
                                                        x.device) for i, r in enumerate(latents)], dim=1))
        tokens = model.first(torch.cat([_tokens(r, model.patch) for r in latents], dim=1))
        clean, seen = model.tproj(embed(torch.zeros(1, device=x.device))), []
        for block in model.blocks:
            tokens = _block(block, tokens, clean, freqs, transformer_options, keep=seen)
        runs[0].seen = seen
    return runs[0].seen


def control_forward(model, x, timesteps, context, transformer_options, runs):
    x = x.squeeze(2)
    batch, _, full_height, full_width = x.shape
    patch = model.patch
    x = pad_to_patch_size(x, (patch, patch))
    height, width = x.shape[-2] // patch, x.shape[-1] // patch

    img = _project(model, x, runs, float(transformer_options["sigmas"].max()))
    references = [run for run in runs if run.reference is not None]

    def embed(steps):
        return model.tmlp(timestep_embedding(steps, model.tdim).unsqueeze(1).to(img.dtype))

    t = embed(timesteps)
    vec = model.tproj(t)

    context = model.txtmlp(model.txtfusion(context, mask=None, transformer_options=transformer_options))
    text = context.shape[1]
    positions = [torch.zeros(batch, text, 3, device=x.device, dtype=torch.float32),
                 _positions(0, height, width, batch, x.device)]
    freqs = model.pe_embedder(torch.cat(positions, dim=1))
    combined = torch.cat((context, img), dim=1)

    if references:
        for block, seen in zip(model.blocks, _see(model, x, references, embed, transformer_options)):
            combined = _block(block, combined, vec, freqs, transformer_options, seen=seen)
    else:
        for block in model.blocks:
            combined = block(combined, vec, freqs, None, transformer_options=transformer_options)

    out = model.last(combined[:, text:], t)
    out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=height, w=width, ph=patch, pw=patch,
                    c=model.channels)
    return out[:, :, :full_height, :full_width].unsqueeze(2)
