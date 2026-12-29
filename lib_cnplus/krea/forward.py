"""Forge Neo's Krea 2 forward with a control picture, in the two ways the control LoRAs were trained with:

references: clean latents after the picture's tokens, on their own position grids and modulated as step 0
(ai-toolkit's edit format; ported from ostris/comfyui-krea2-ostris-edit, _forward_with_refs). Forge's own edit mode is
another format: its references come before the picture and share its step.

projections: the control latent joined to the noisy one channel by channel, through a wider input layer
(Krea-2-controlnet's depth).
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from backend.nn.flux import timestep_embedding
from backend.utils import pad_to_patch_size
from einops import rearrange

from .. import hooks


@dataclass
class KreaRun:
    """What one unit adds. projection: (weight, bias, latent), used while in_range(sigma)."""

    reference: torch.Tensor | None = None
    projection: tuple | None = None
    in_range: object = field(default=lambda sigma: True)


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


def _block(block, x, vec, clean, split, freqs, transformer_options):
    """A block where the tokens from split on are references: they are modulated as step 0."""
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    clean = block.mod(clean)

    def modulated(norm, scale, shift, clean_scale, clean_shift):
        return torch.cat((norm.modulated(x[:, :split], scale, shift),
                          norm.modulated(x[:, split:], clean_scale, clean_shift)), dim=1)

    y = block.attn(modulated(block.prenorm, prescale, preshift, clean[0], clean[1]), freqs, None,
                   transformer_options=transformer_options)
    x[:, :split].addcmul_(pregate, y[:, :split])
    x[:, split:].addcmul_(clean[2], y[:, split:])
    y = block.mlp(modulated(block.postnorm, postscale, postshift, clean[3], clean[4]))
    x[:, :split].addcmul_(postgate, y[:, :split])
    x[:, split:].addcmul_(clean[5], y[:, split:])
    return x


def control_forward(model, x, timesteps, context, transformer_options, runs):
    x = x.squeeze(2)
    batch, _, full_height, full_width = x.shape
    patch = model.patch
    x = pad_to_patch_size(x, (patch, patch))
    height, width = x.shape[-2] // patch, x.shape[-1] // patch

    img = _project(model, x, runs, float(transformer_options["sigmas"].max()))
    references = [pad_to_patch_size(_batch(run.reference, x), (patch, patch))
                  for run in runs if run.reference is not None]

    def embed(steps):
        return model.tmlp(timestep_embedding(steps, model.tdim).unsqueeze(1).to(img.dtype))

    t = embed(timesteps)
    vec = model.tproj(t)

    context = model.txtmlp(model.txtfusion(context, mask=None, transformer_options=transformer_options))
    text, picture = context.shape[1], img.shape[1]
    positions = [torch.zeros(batch, text, 3, device=x.device, dtype=torch.float32),
                 _positions(0, height, width, batch, x.device)]
    positions += [_positions(i + 1, r.shape[-2] // patch, r.shape[-1] // patch, batch, x.device)
                  for i, r in enumerate(references)]
    freqs = model.pe_embedder(torch.cat(positions, dim=1))
    combined = torch.cat((context, img, *(model.first(_tokens(r, patch)) for r in references)), dim=1)
    split = text + picture

    if references:
        clean = model.tproj(embed(torch.zeros_like(timesteps)))
        for block in model.blocks:
            combined = _block(block, combined, vec, clean, split, freqs, transformer_options)
    else:
        for block in model.blocks:
            combined = block(combined, vec, freqs, None, transformer_options=transformer_options)

    out = model.last(combined[:, text:split], t)
    out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=height, w=width, ph=patch, pw=patch,
                    c=model.channels)
    return out[:, :, :full_height, :full_width].unsqueeze(2)
