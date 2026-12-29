# From comfyui-krea2-ostris-edit (https://github.com/ostris/comfyui-krea2-ostris-edit,
# commit 7756566160c4a1b24bb1bd9f0ff3ced1a83d7547, nodes.py), MIT License, Copyright ostris; unmodified below the
# stand-ins. Only the tests use it.

import types

import torch
from backend.nn.flux import timestep_embedding
from backend.utils import pad_to_patch_size
from einops import rearrange

comfy = types.SimpleNamespace(
    ldm=types.SimpleNamespace(common_dit=types.SimpleNamespace(pad_to_patch_size=pad_to_patch_size)),
    utils=types.SimpleNamespace(repeat_to_batch_size=lambda x, n: x if x.shape[0] == n else x.repeat(n, 1, 1, 1)))


def _pack_refs(dit, ref_latents, bs, device, dtype):
    """Patchify reference latents into tokens + RoPE positions: each reference
    gets axis-0 index i+1 with its own y/x grid from 0. Returns
    ``(reftok (B, Lr, C*p*p), refpos (B, Lr, 3))``."""
    patch = dit.patch
    ref_tokens = []
    ref_pos = []
    for i, ref in enumerate(ref_latents):
        if ref.ndim == 5:  # (B, C, T, H, W) Wan21 layout, T == 1 for images
            rb, rc, rt, rh5, rw5 = ref.shape
            ref = ref.reshape(rb * rt, rc, rh5, rw5)
        ref = comfy.ldm.common_dit.pad_to_patch_size(
            ref.to(device, dtype), (patch, patch)
        )
        ref = comfy.utils.repeat_to_batch_size(ref, bs)
        rh, rw = ref.shape[-2] // patch, ref.shape[-1] // patch
        ref_tokens.append(
            rearrange(ref, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        )
        rid = torch.zeros(rh, rw, 3, device=device, dtype=torch.float32)
        rid[..., 0] = i + 1.0
        rid[..., 1] = torch.arange(rh, device=device, dtype=torch.float32)[:, None]
        rid[..., 2] = torch.arange(rw, device=device, dtype=torch.float32)[None, :]
        ref_pos.append(rid.reshape(1, rh * rw, 3).repeat(bs, 1, 1))
    return torch.cat(ref_tokens, dim=1), torch.cat(ref_pos, dim=1)


def _block_ref_forward(block, x, vec, refvec, split, freqs, transformer_options):
    """SingleStreamBlock forward with per-span modulation: tokens ``[:split]``
    (text + noisy image) use ``vec`` (real t), tokens ``[split:]`` (clean
    reference tokens) use ``refvec`` (t=0)."""
    m = block.mod(vec)
    r = block.mod(refvec)

    def mod(h, scale, shift):
        return torch.cat(
            (
                (1 + m[scale]) * h[:, :split] + m[shift],
                (1 + r[scale]) * h[:, split:] + r[shift],
            ),
            dim=1,
        )

    def gate(h, g):
        return torch.cat((m[g] * h[:, :split], r[g] * h[:, split:]), dim=1)

    x = x + gate(
        block.attn(
            mod(block.prenorm(x), 0, 1),
            freqs,
            None,
            transformer_options=transformer_options,
        ),
        2,
    )
    x = x + gate(block.mlp(mod(block.postnorm(x), 3, 4)), 5)
    return x


def _forward_with_refs(self, x, timesteps, context, ref_latents, transformer_options):
    """Krea 2 SingleStreamDiT forward with reference latents appended at t=0
    ("index_timestep_zero"). Mirrors comfy.ldm.krea2.model.SingleStreamDiT._forward
    (including the 5D Wan21-latent handling) with the ref packing / modulation
    additions."""
    temporal = x.ndim == 5
    if temporal:
        b5, c5, t5, h5, w5 = x.shape
        x = x.reshape(b5 * t5, c5, h5, w5)
    bs, c, H_orig, W_orig = x.shape
    patch = self.patch
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
    H, W = x.shape[-2], x.shape[-1]
    h_, w_ = H // patch, W // patch
    device = x.device

    context = self._unpack_context(context)

    img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

    # Pack each reference: RoPE axis-0 index i+1, own y/x grid from 0.
    reftok, refpos = _pack_refs(self, ref_latents, bs, device, x.dtype)
    reflen = reftok.shape[1]

    img = self.first(torch.cat((img, reftok), dim=1))

    t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
    tvec = self.tproj(t)
    t0 = self.tmlp(
        timestep_embedding(torch.zeros_like(timesteps), self.tdim)
        .unsqueeze(1)
        .to(img.dtype)
    )
    tvec0 = self.tproj(t0)

    context = self.txtfusion(
        context, mask=None, transformer_options=transformer_options
    )
    context = self.txtmlp(context)

    txtlen, imglen = context.shape[1], img.shape[1]
    combined = torch.cat((context, img), dim=1)
    split = txtlen + imglen - reflen  # ref span start

    txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
    imgids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
    imgids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    imgids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    imgpos = imgids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)
    pos = torch.cat((txtpos, imgpos, refpos), dim=1)

    freqs = self.pe_embedder(pos)

    for block in self.blocks:
        combined = _block_ref_forward(
            block, combined, tvec, tvec0, split, freqs, transformer_options
        )

    final = self.last(combined, t)
    out = final[:, txtlen:split, :]  # noisy target tokens only
    out = rearrange(
        out,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h_,
        w=w_,
        ph=patch,
        pw=patch,
        c=self.channels,
    )
    out = out[:, :, :H_orig, :W_orig]
    if temporal:
        out = out.reshape(b5, t5, self.channels, H_orig, W_orig).movedim(1, 2)
    return out
