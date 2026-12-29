"""The Z-Image control branch on Forge Neo's own model, against ComfyUI's model and patch."""

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import forge_env  # noqa: F401
import torch
from backend.nn.lumina import NextDiT, pad_to_patch_size
from reference import comfy_zimage_control as comfy
from safetensors.torch import save_file
from tiny import Ops, build, patcher_for

from lib_cnplus import hooks, loading
from lib_cnplus.patching import Hint
from lib_cnplus.zimage.model import ZImageControlBranch, config_from, convert, is_control_branch
from lib_cnplus.zimage.patch import ZImageRun
from lib_cnplus.zimage.patcher import ZImageControlPatcher

DIM, HEADS, LAYERS, TEXT = 256, 8, 30, 5


def base_model():
    return build(NextDiT, scale=0.05, in_channels=16, dim=DIM, n_layers=LAYERS, n_heads=HEADS, n_kv_heads=HEADS,
                 ffn_dim_multiplier=8.0 / 3.0, qk_norm=True, cap_feat_dim=24, axes_dims=(8, 12, 12),
                 z_image_modulation=True, time_scale=1000.0, pad_tokens_multiple=32)


def file_names(state_dict):
    """The names alibaba-pai's files use, from those of the block."""
    out = {}
    for k, v in state_dict.items():
        if k.endswith(".attention.qkv.weight"):
            for name, part in zip("qkv", v.chunk(3)):
                out[k.replace("qkv", f"to_{name}")] = part.contiguous().clone()
        else:
            out[k.replace(".attention.out.", ".attention.to_out.0.").replace(".q_norm.", ".norm_q.")
                .replace(".k_norm.", ".norm_k.")] = v.contiguous().clone()
    return out


def comfy_forward(model, patch, x, sigma, context):
    """Forge's NextDiT.forward and patchify_and_embed with ComfyUI's two patch calls in them."""
    h, w = x.shape[-2:]
    options = {}
    orig_x = x = pad_to_patch_size(x, (2, 2))
    t = model.t_embedder((1.0 - sigma) * model.time_scale, dtype=x.dtype)
    refiner = list(model.noise_refiner)
    first = {}

    def patched(i, layer):
        def run(img, mask, pe, vec, transformer_options={}):
            first.setdefault("x", img)
            out = layer(img, mask, pe, vec)
            got = patch({"img": out, "img_input": first["x"], "txt": None, "pe": pe, "vec": vec, "x": orig_x,
                         "block_index": i, "transformer_options": options, "block_type": "noise_refiner"})
            return got.get("img", out)
        return run

    fake = types.SimpleNamespace(**{k: getattr(model, k) for k in (
        "patch_size", "pad_tokens_multiple", "x_embedder", "rope_embedder", "context_refiner", "x_pad_token",
        "cap_pad_token")}, noise_refiner=[patched(i, layer) for i, layer in enumerate(refiner)])
    img, mask, sizes, caps, freqs = NextDiT.patchify_and_embed(fake, x, model.cap_embedder(context), None, t, None)
    img_input, cap = img, caps[0]
    for i, layer in enumerate(model.layers):
        img = layer(img, mask, freqs, t)
        patch({"img": img[:, cap:], "img_input": img_input[:, cap:], "txt": img[:, :cap], "pe": freqs[:, cap:],
               "vec": t, "x": x, "block_index": i, "transformer_options": options})
    img = model.final_layer(img, t)
    return -model.unpatchify(img, sizes, caps, return_tensor=True)[:, :, :h, :w]


class ZImage(unittest.TestCase):
    H, W = 12, 8

    @classmethod
    def setUpClass(cls):
        cls.model = base_model()

    def setUp(self):
        g = torch.Generator().manual_seed(5)
        self.x = torch.randn(2, 16, self.H, self.W, generator=g)
        self.context = torch.randn(2, TEXT, 24, generator=g)
        self.sigma = torch.tensor([0.7, 0.7])
        self.control = torch.randn(1, 16, self.H, self.W, generator=g)
        self.source = torch.randn(1, 16, self.H, self.W, generator=g)
        self.gray = torch.randn(1, 16, self.H, self.W, generator=g)
        self.keep = (torch.rand(1, 1, self.H, self.W, generator=g) > 0.5).float()

    def branch(self, **options):
        return build(ZImageControlBranch, seed=1, scale=0.05, dim=DIM, heads=HEADS, **options)

    def run_with(self, *runs, x=None, context=None, sigma=None):
        unet = patcher_for(self.model)
        for run in runs:
            run.register(unet)
        x, sigma = self.x if x is None else x, self.sigma if sigma is None else sigma
        options = {**unet.clone().model_options["transformer_options"], "sigmas": sigma}
        with torch.inference_mode():
            return self.model(x.clone(), sigma, self.context if context is None else context,
                              transformer_options=options)

    def compare(self, branch, comfy_options, hint, strength=0.8):
        reference = build(comfy.ZImage_Control, seed=1, scale=0.05, dim=DIM, n_heads=HEADS, n_kv_heads=HEADS, operations=Ops,
                          **comfy_options)
        reference.load_state_dict(branch.state_dict())
        encoded = hint.tensor()
        vae = types.SimpleNamespace(spacial_compression_encode=lambda: 8)
        with mock.patch.object(comfy.ZImageControlPatch, "encode_latent_cond", lambda *a, **k: encoded):
            patch = comfy.ZImageControlPatch(types.SimpleNamespace(model=reference), vae,
                                             torch.zeros(1, self.H * 8, self.W * 8, 3), strength)
            with torch.inference_mode():
                expected = comfy_forward(self.model, patch, self.x.clone(), self.sigma, self.context)
        got = self.run_with(ZImageRun(branch, hint, strength))
        self.assertGreater((got - self.run_with()).abs().max(), 1e-3)
        self.assertTrue(torch.equal(got, expected), float((got - expected).abs().max()))

    def compare_hints(self, layers):
        for hint in (Hint(self.control, blank=self.gray), Hint(None, self.keep, self.source, self.gray),
                     Hint(self.control, self.keep, self.source, self.gray)):
            with self.subTest(control=hint.control is not None, inpaint=hint.source is not None):
                self.compare(self.branch(num_layers=layers),
                             dict(n_control_layers=layers, additional_in_dim=17, refiner_control=True), hint)

    def test_union_and_tile_match_comfyui(self):
        self.compare_hints(15)

    def test_lite_matches_comfyui(self):
        self.compare_hints(3)

    def test_matches_comfyui_on_the_older_versions(self):
        legacy = self.branch(num_layers=15, legacy=True)
        self.compare(legacy, dict(n_control_layers=15, additional_in_dim=17, refiner_control=True, broken=True),
                     Hint(self.control, blank=self.gray))
        first = self.branch(num_layers=6, channels=16, refiner_control=False)
        self.compare(first, dict(n_control_layers=6), Hint(self.control, inpaint_channels=False))

    def test_file(self):
        for options in (dict(num_layers=15), dict(num_layers=3), dict(num_layers=6, channels=16,
                                                                       refiner_control=False)):
            branch = self.branch(**options)
            names = file_names(branch.state_dict())
            self.assertTrue(is_control_branch(names))
            theirs = comfy.z_image_convert(dict(names))
            convert(names)
            self.assertEqual(set(names), set(theirs))
            self.assertTrue(all(torch.equal(names[k], theirs[k]) for k in names))
            config = config_from(names)
            self.assertEqual({k: config[k] for k in options}, options)
            self.assertFalse(config["legacy"])
        names["control_noise_refiner.0.after_proj.weight"] = torch.zeros(DIM, DIM)
        self.assertTrue(config_from(names)["legacy"])

    def test_loads_through_forge(self):
        branch = self.branch(num_layers=3)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = str(Path(folder) / "lite.safetensors")
            save_file({k: v.to(torch.bfloat16) for k, v in file_names(branch.state_dict()).items()}, path)
            with mock.patch.object(loading, "_cache_size", lambda: 1):
                loaded = loading.cached(path, torch.float32, ZImageControlPatcher.build).model
            branch.load_state_dict({k: v.to(torch.bfloat16).float() for k, v in branch.state_dict().items()})
            hint = Hint(self.control, blank=self.gray)
            self.assertTrue(torch.allclose(self.run_with(ZImageRun(loaded, hint)),
                                           self.run_with(ZImageRun(branch, hint)), atol=1e-5))
            loading._CACHE.clear()

    def test_the_model_is_as_before_without_a_run(self):
        fresh = base_model()
        with torch.inference_mode():
            expected = fresh(self.x.clone(), self.sigma, self.context, transformer_options={})
        self.run_with(ZImageRun(self.branch(num_layers=3), Hint(self.control)))
        self.assertTrue(torch.equal(self.run_with(), expected))
        self.assertTrue(all(len(layer._forward_hooks) <= 1 for layer in self.model.layers))

    def test_strength_range_region_and_size(self):
        plain, branch = self.run_with(), self.branch(num_layers=3)
        hint = Hint(self.control)
        self.assertTrue(torch.equal(self.run_with(ZImageRun(branch, hint, 0.0)), plain))
        late = ZImageRun(branch, hint, sigma_range=lambda start, end: (0.5, 0.0))
        self.assertTrue(torch.equal(self.run_with(late), plain))
        nothing = ZImageRun(branch, hint, region=torch.zeros(1, 1, self.H, self.W))
        self.assertTrue(torch.equal(self.run_with(nothing), plain))
        messages = []
        tiles = ZImageRun(branch, Hint(torch.zeros(1, 16, self.H * 3, self.W)), warn=messages.append)
        self.assertTrue(torch.equal(self.run_with(tiles), plain))
        self.assertEqual(len(messages), 1)
        run = ZImageRun(branch, hint)
        self.run_with(run)
        self.assertIsNone(run.stream)
        self.assertIsNone(run.first_input)

    def test_odd_sizes_batches_and_two_units(self):
        branch = self.branch(num_layers=3)
        x = torch.randn(1, 16, 11, 7)
        odd = dict(x=x, context=self.context[:1], sigma=self.sigma[:1])
        out = self.run_with(ZImageRun(branch, Hint(torch.randn(1, 16, 11, 7))), **odd)
        self.assertEqual(out.shape, x.shape)
        self.assertFalse(torch.equal(out, self.run_with(**odd)))
        pair = self.run_with(ZImageRun(branch, Hint(torch.cat([self.control, self.source]))))
        for i, image in enumerate((self.control, self.source)):
            alone = self.run_with(ZImageRun(branch, Hint(image)), x=self.x[i:i + 1], context=self.context[i:i + 1],
                                  sigma=self.sigma[:1])
            self.assertTrue(torch.allclose(pair[i:i + 1], alone, atol=1e-4))
        first, second = ZImageRun(branch, Hint(self.control)), ZImageRun(branch, Hint(self.source), 0.5)
        unet = patcher_for(self.model)
        first.register(unet)
        second.register(unet)
        self.assertEqual(hooks.runs(unet), [first, second])
        self.assertFalse(torch.equal(self.run_with(first, second), self.run_with(ZImageRun(branch,
                                                                                         Hint(self.control)))))


if __name__ == "__main__":
    unittest.main()
