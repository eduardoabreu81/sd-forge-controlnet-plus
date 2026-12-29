"""The Qwen-Image 2.1 control branch on Forge Neo's own model and patcher, against ComfyUI's implementation."""

import tempfile
import types
import unittest
from pathlib import Path

import forge_env  # noqa: F401
import torch
from backend.nn.qwen21 import QwenImage21Transformer2DModel
from backend.patcher.unet import UnetPatcher
from reference.comfy_qwen21_control import QwenImage21FunControl
from safetensors.torch import save_file

from lib_cnplus.qwen21.model import QwenImage21ControlBranch, config_from, is_control_branch
from lib_cnplus.qwen21.patch import ControlPatch, build_hint, registered

DIM, HEAD, BASE_BLOCKS, BLOCKS, H, W, TEXT = 64, 32, 8, 4, 6, 4, 5


class Ops:
    @staticmethod
    def Linear(a, b, bias=True, dtype=None, device=None):
        return torch.nn.Linear(a, b, bias=bias)


def fill(module, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.15)
    return module.eval().requires_grad_(False)


def base_model():
    from backend.operations import using_forge_operations

    with using_forge_operations(dtype=torch.float32, device=torch.device("cpu"), sd_dtype=torch.float16):
        model = QwenImage21Transformer2DModel(num_layers=BASE_BLOCKS, attention_head_dim=HEAD,
                                              num_attention_heads=DIM // HEAD, context_in_dim=24,
                                              axes_dims_rope=(8, 12, 12), fused_mlp=False)
    return fill(model, 0)


def branch(cls=QwenImage21ControlBranch, **options):
    from backend.operations import using_forge_operations

    if cls is QwenImage21ControlBranch:
        options["head_dim"] = HEAD
    with using_forge_operations(dtype=torch.float32, device=torch.device("cpu"), sd_dtype=torch.float16):
        return fill(cls(num_blocks=BLOCKS, inner_dim=DIM, mlp_ratio=3, fused_mlp=False, **options), 1)


def patcher_for(model):
    holder = torch.nn.Module()
    holder.diffusion_model = model
    unet = UnetPatcher.__new__(UnetPatcher)
    from backend.patcher.base import ModelPatcher

    ModelPatcher.__init__(unet, holder, torch.device("cpu"), torch.device("cpu"))
    unet.controlnet_linked_list = None
    unet.extra_preserved_memory_during_sampling = 0
    unet.extra_model_patchers_during_sampling = []
    unet.extra_concat_condition = None
    return unet


def comfy_run(model, control_branch, x, sigma, context, hint, strength):
    """ComfyUI's QwenImage21FunControlPatch, its before_block and after_block written out in one loop."""
    layers = list(range(0, BASE_BLOCKS, BASE_BLOCKS // BLOCKS))
    state = {}

    def patch(i):
        def run(args, extra):
            if i == layers[0]:
                state["pristine"] = args["img"].clone()
            out = extra["original_block"](args)
            index = layers.index(i)
            if index == 0:
                state["stream"] = control_branch.init_stream(state["pristine"], hint.flatten(2).transpose(1, 2),
                                                             args["prefix_len"])
            state["stream"], skip = control_branch.step(index, state["stream"], args["mod"], args["pe"],
                                                        args["attn_fn"], args["prefix_len"],
                                                        args["transformer_options"])
            out["img"].add_(skip, alpha=strength)
            return out
        return run

    options = {"patches_replace": {"dit": {("single_block", i): patch(i) for i in layers}}, "sigmas": sigma}
    return model(x.clone(), sigma, context, transformer_options=options)


class Qwen21Control(unittest.TestCase):
    def setUp(self):
        from backend.args import dynamic_args

        dynamic_args.ref_latents, dynamic_args.image_slots = [], None
        g = torch.Generator().manual_seed(7)
        self.model, self.branch = base_model(), branch()
        self.x = torch.randn(2, 64, H, W, generator=g)
        self.context = torch.randn(2, TEXT, 24, generator=g)
        self.sigma = torch.tensor([0.6, 0.6])
        self.control = torch.randn(1, 64, H, W, generator=g)
        self.source = torch.randn(1, 64, H, W, generator=g)
        self.keep = (torch.rand(1, 1, H, W, generator=g) > 0.5).float()

    def run_with(self, *patches, sigma=None, x=None, context=None):
        unet = patcher_for(self.model)
        for patch in patches:
            patch.register(unet)
        sigma = self.sigma if sigma is None else sigma
        options = {**unet.clone().model_options["transformer_options"], "sigmas": sigma}
        with torch.inference_mode():
            return self.model((self.x if x is None else x).clone(), sigma,
                              self.context if context is None else context, transformer_options=options)

    def patch(self, hint=None, **options):
        return ControlPatch(self.branch, build_hint(self.control, None, None) if hint is None else hint, **options)

    def test_matches_comfyui(self):
        comfy = branch(QwenImage21FunControl, attention_head_dim=HEAD, operations=Ops)
        comfy.load_state_dict(self.branch.state_dict())
        from backend.args import dynamic_args

        for refs in ([], [torch.randn(1, 64, 4, 4)]):
            dynamic_args.ref_latents = refs
            for hint in (build_hint(self.control, None, None), build_hint(None, self.keep, self.source),
                         build_hint(self.control, self.keep, self.source)):
                with torch.inference_mode():
                    expected = comfy_run(self.model, comfy, self.x, self.sigma, self.context, hint, 0.8)
                got = self.run_with(self.patch(hint, strength=0.8))
                self.assertTrue(torch.equal(got, expected))
                self.assertGreater((got - self.run_with()).abs().max(), 1e-3)

    def test_no_strength_and_outside_the_range_change_nothing(self):
        plain = self.run_with()
        self.assertTrue(torch.equal(self.run_with(self.patch(strength=0.0)), plain))
        late = self.patch(end=0.3, sigma_range=lambda start, end: (float("inf"), 0.7))
        self.assertTrue(torch.equal(self.run_with(late), plain))
        self.assertFalse(torch.equal(self.run_with(late, sigma=torch.tensor([0.9, 0.9])),
                                     self.run_with(sigma=torch.tensor([0.9, 0.9]))))

    def test_region_limits_the_control(self):
        plain, full = self.run_with(), self.run_with(self.patch())
        everything = self.patch(region=torch.ones(1, 1, H, W))
        self.assertTrue(torch.allclose(self.run_with(everything), full, atol=1e-5))
        nothing = self.run_with(self.patch(region=torch.zeros(1, 1, H, W)))
        # the text rows still get the control, so only the direct change is gone
        self.assertLess((nothing - plain).abs().mean(), (full - plain).abs().mean())

    def test_control_and_inpaint_units_become_one_run(self):
        both = self.run_with(self.patch(build_hint(self.control, self.keep, self.source)))
        control, inpaint = self.patch(), self.patch(build_hint(None, self.keep, self.source), inpaint=True)
        self.assertTrue(control.merge(inpaint))
        self.assertTrue(torch.equal(self.run_with(control), both))
        self.assertFalse(control.merge(self.patch()))
        self.assertFalse(self.patch().merge(self.patch(build_hint(None, self.keep, self.source), inpaint=True,
                                                       strength=0.5)))

    def test_two_controls_are_chained(self):
        first, second = self.patch(), self.patch(build_hint(self.source, None, None), strength=0.5)
        unet = patcher_for(self.model)
        first.register(unet)
        second.register(unet)
        self.assertEqual(registered(unet), [second, first])
        two = self.run_with(self.patch(), self.patch(build_hint(self.source, None, None), strength=0.5))
        self.assertFalse(torch.allclose(two, self.run_with(self.patch())))

    def test_a_control_image_per_picture(self):
        pair = torch.cat([self.control, self.source])
        together = self.run_with(self.patch(build_hint(pair, None, None)))
        for i, image in enumerate((self.control, self.source)):
            alone = self.run_with(self.patch(build_hint(image, None, None)), x=self.x[i:i + 1],
                                  context=self.context[i:i + 1], sigma=self.sigma[:1])
            self.assertTrue(torch.allclose(together[i:i + 1], alone, atol=1e-5))
        # prompt and negative prompt in one call: [a, b, a, b]
        doubled = self.run_with(self.patch(build_hint(pair, None, None)), x=self.x.repeat(2, 1, 1, 1),
                                context=self.context.repeat(2, 1, 1), sigma=self.sigma.repeat(2))
        self.assertTrue(torch.allclose(doubled[:2], together, atol=1e-5))
        self.assertTrue(torch.allclose(doubled[2:], together, atol=1e-5))

    def test_another_size_is_left_out_with_one_message(self):
        messages = []
        patch = self.patch(torch.zeros(1, 129, H + 2, W), warn=messages.append)
        self.assertTrue(torch.equal(self.run_with(patch), self.run_with()))
        self.run_with(patch)
        self.assertEqual(len(messages), 1)

    def test_nothing_is_kept_after_a_run(self):
        patch = self.patch()
        self.run_with(patch)
        self.assertIsNone(patch.stream)
        self.assertIsNone(patch.pristine)

    def test_loads_a_file_through_forge(self):
        from unittest import mock

        from lib_cnplus import loading
        from lib_cnplus.qwen21.patcher import _build

        weights = {k: v.to(torch.bfloat16).contiguous() for k, v in self.branch.state_dict().items()}
        self.assertTrue(is_control_branch(weights))
        self.assertEqual(config_from({k: tuple(v.shape) for k, v in weights.items()}),
                         dict(num_blocks=BLOCKS, inner_dim=DIM, head_dim=HEAD, mlp_ratio=3, fused_mlp=False))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = str(Path(folder) / "union.safetensors")
            save_file(weights, path)
            with mock.patch.object(loading, "_cache_size", lambda: 1):
                patcher = loading.cached(path, torch.float32, _build)
                self.assertIs(loading.cached(path, torch.float32, _build), patcher)
            hint = build_hint(self.control, None, None)
            got = self.run_with(ControlPatch(patcher.model, hint))
            rounded = branch()
            rounded.load_state_dict({k: v.float() for k, v in weights.items()})
            self.assertTrue(torch.allclose(got, self.run_with(ControlPatch(rounded, hint)), atol=1e-5))
            loading._CACHE.clear()


class Patcher(unittest.TestCase):
    """The control image's way from the ControlNet unit to the hint, with a VAE that only averages pixels."""

    def model(self):
        def encode(pixels):
            self.assertEqual(pixels.shape[-1], 4)
            self.seen = pixels
            small = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), 16)
            return small.mean(1, keepdim=True).repeat(1, 64, 1, 1)

        vae = types.SimpleNamespace(encode=encode, first_stage_model=types.SimpleNamespace(process_in=lambda x: x))
        return types.SimpleNamespace(forge_objects=types.SimpleNamespace(vae=vae))

    def patcher(self):
        from lib_cnplus.qwen21.patcher import QwenImage21ControlPatcher

        return QwenImage21ControlPatcher("unused")

    def test_control_image(self):
        hint, inpaint = self.patcher().hint(self.model(), torch.rand(3, 3, 96, 64)[:1].repeat(3, 1, 1, 1), 6, 4)
        self.assertFalse(inpaint)
        self.assertEqual(hint.shape, (1, 129, 6, 4))
        self.assertEqual(hint[:, 64:].abs().max(), 0)

    def test_inpaint_image(self):
        cond = torch.full((1, 3, 96, 64), 0.8)
        cond[:, :, :48] = -1.0
        hint, inpaint = self.patcher().hint(self.model(), cond, 6, 4)
        self.assertTrue(inpaint)
        self.assertEqual(hint[:, :64].abs().max(), 0)
        self.assertEqual(hint[0, 64, :, 0].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertTrue(torch.allclose(self.seen[0, :48, :, :3], torch.tensor(0.5)))
        self.assertTrue(torch.allclose(self.seen[0, 48:, :, :3], torch.tensor(0.8)))
        self.assertTrue(bool((self.seen[..., 3] == 1).all()))

    def test_other_files_are_not_taken(self):
        from lib_cnplus.qwen21.patcher import QwenImage21ControlPatcher

        for keys in (["zero_convs.0.0.weight"], ["lllite_dit.x"], ["control_blocks.0.after_proj.weight"]):
            self.assertIsNone(QwenImage21ControlPatcher.try_build_from_state_dict(dict.fromkeys(keys), "x"))


if __name__ == "__main__":
    unittest.main()
