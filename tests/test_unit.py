"""The whole way through Forge Neo's own ControlNet script: units in, a changed Qwen-Image 2.1 out."""

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import forge_env
import numpy as np
import torch
from safetensors.torch import save_file

sys.path[:0] = [os.path.join(forge_env.FORGE, "extensions-builtin", name)
                for name in ("sd_forge_controlnet", "forge_preprocessor_inpaint", "forge_legacy_preprocessors")]
# the smallest start of the interface that ControlNet's script and the preprocessors need
from modules import shared_init

shared_init.initialize()
from modules import processing  # noqa: F401, I001  Forge's modules import each other: this one goes first
from backend.modules.k_prediction import PredictionFlux
from lib_controlnet import global_state
from lib_controlnet.external_code import ControlNetUnit
from modules.processing import StableDiffusionProcessing, StableDiffusionProcessingTxt2Img
from modules_forge.shared import add_supported_control_model
from test_qwen21 import H, W, base_model, branch, patcher_for
import test_zimage

from lib_cnplus import hooks, loading
from lib_cnplus.qwen21.patch import registered
from lib_cnplus.qwen21.patcher import QwenImage21ControlPatcher
from lib_cnplus.zimage.patcher import ZImageControlPatcher
from modules import script_loading

CONTROLNET = script_loading.load_module(os.path.join(forge_env.FORGE, "extensions-builtin", "sd_forge_controlnet",
                                                     "scripts", "controlnet.py"))
script_loading.load_module(os.path.join(forge_env.FORGE, "extensions-builtin", "forge_preprocessor_inpaint", "scripts",
                                        "preprocessor_inpaint.py"))
add_supported_control_model(QwenImage21ControlPatcher)
add_supported_control_model(ZImageControlPatcher)


class FakeVAE:
    """scale pixels to 1, the mean of the channels; decoding is not needed."""

    first_stage_model = types.SimpleNamespace(process_in=lambda x: x)

    def __init__(self, scale=16, latent=64, channels=4):
        self.scale, self.latent, self.channels = scale, latent, channels

    def encode(self, pixels):
        assert pixels.shape[-1] == self.channels
        small = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), self.scale)
        return small.mean(1, keepdim=True).repeat(1, self.latent, 1, 1)


class Units(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        path = str(Path(cls.folder.name) / "qwen21-union.safetensors")
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in branch().state_dict().items()}, path)
        lite = str(Path(cls.folder.name) / "zimage-union-lite.safetensors")
        weights = test_zimage.build(test_zimage.ZImageControlBranch, seed=1, scale=0.05, dim=test_zimage.DIM,
                                    heads=test_zimage.HEADS, num_layers=3).state_dict()
        save_file({k: v.to(torch.bfloat16) for k, v in test_zimage.file_names(weights).items()}, lite)
        global_state.controlnet_filename_dict = {"None": None, "union": path, "zimage": lite}
        cls.base = base_model()

    @classmethod
    def tearDownClass(cls):
        loading._CACHE.clear()
        cls.folder.cleanup()

    def setUp(self):
        from backend.args import dynamic_args

        dynamic_args.ref_latents, dynamic_args.image_slots = [], None
        g = torch.Generator().manual_seed(3)
        self.x = torch.randn(1, 64, H, W, generator=g)
        self.context = torch.randn(1, 5, 24, generator=g)
        self.picture = np.random.default_rng(0).integers(0, 255, (H * 16, W * 16, 3), dtype=np.uint8)
        self.drawn = np.zeros((H * 16, W * 16, 4), dtype=np.uint8)
        self.drawn[:H * 8, :, 3] = 255

    def process(self, hires=False, base=None, vae=None):
        unet = patcher_for(base or self.base)
        unet.model.computation_dtype = torch.float32
        unet.model.predictor = PredictionFlux(types.SimpleNamespace(sampling_settings={"shift": 0.69}))
        p = StableDiffusionProcessingTxt2Img.__new__(StableDiffusionProcessingTxt2Img)
        p.__dict__.update(width=W * 16, height=H * 16, enable_hr=hires, hr_scale=2.0, hr_resize_x=0, hr_resize_y=0,
                          batch_size=1, is_hr_pass=False, extra_result_images=[], extra_generation_params={},
                          comments={}, resize_mode=0, seed=1, all_seeds=[1], steps=8, script_args=())
        p.sampler_name = "Euler"
        objects = types.SimpleNamespace(unet=unet, vae=vae or FakeVAE())
        p.__dict__["test_model"] = types.SimpleNamespace(forge_objects=objects, is_sdxl=False)
        patch = mock.patch.object(StableDiffusionProcessing, "sd_model", property(lambda self: self.test_model))
        patch.start()
        self.addCleanup(patch.stop)
        return p

    def run_units(self, *units, p=None, x=None, sigma=0.5):
        p, x = p or self.process(), self.x if x is None else x
        script = CONTROLNET.ControlNetForForgeOfficial()
        script.process(p, *units)
        script.process_before_every_sampling(p, *units, x=x, noise=x, c=None, uc=None)
        return p, self.sample(p, x, sigma)

    def sample(self, p, x, sigma=0.5):
        unet = p.sd_model.forge_objects.unet
        options = {**unet.model_options["transformer_options"], "sigmas": torch.tensor([sigma])}
        with torch.inference_mode():
            return self.base(x.clone(), torch.tensor([sigma]), self.context, transformer_options=options)

    def unit(self, module="None", mask=False, **options):
        return ControlNetUnit(enabled=True, module=module, model="union", image=self.picture, processor_res=512,
                              threshold_a=1, threshold_b=1, image_fg=self.drawn if mask else None, **options)

    def test_a_control_unit(self):
        plain = self.sample(self.process(), self.x)
        p, out = self.run_units(self.unit())
        self.assertGreater((out - plain).abs().max(), 1e-3)
        self.assertEqual(p.comments, {})
        unet = p.sd_model.forge_objects.unet
        self.assertEqual(len(registered(unet)), 1)
        self.assertEqual(len(unet.extra_model_patchers_during_sampling), 1)
        self.assertIsNone(registered(unet)[0].region)

    def test_weight_and_range(self):
        plain = self.sample(self.process(), self.x)
        full, half = self.run_units(self.unit())[1], self.run_units(self.unit(weight=0.5))[1]
        self.assertLess((half - plain).abs().mean(), (full - plain).abs().mean())
        p, late = self.run_units(self.unit(guidance_start=0.0, guidance_end=0.2), sigma=0.1)
        self.assertTrue(torch.equal(late, self.sample(self.process(), self.x, 0.1)))
        self.assertFalse(torch.equal(self.sample(p, self.x, 0.99), self.sample(self.process(), self.x, 0.99)))

    def test_a_mask_on_a_control_unit_is_its_region(self):
        p, _ = self.run_units(self.unit(mask=True))
        region = registered(p.sd_model.forge_objects.unet)[0].region[0, 0]
        # a soft edge, on for the drawn half
        self.assertEqual((region[:, 0] > 0.5).tolist(), [True] * 3 + [False] * 3)

    def test_inpaint_unit(self):
        # the LaMa model fills the hole first; it would be downloaded here
        lama = type(global_state.get_preprocessor("inpaint_only+lama"))
        fill = mock.patch.object(lama, "__call__", lambda self, input_image, **options: input_image)
        fill.start()
        self.addCleanup(fill.stop)
        for module in ("inpaint_global_harmonious", "inpaint_only", "inpaint_only+lama"):
            p, _ = self.run_units(self.unit(module, mask=True))
            patch = registered(p.sd_model.forge_objects.unet)[0]
            self.assertIsNone(patch.hint.control)
            self.assertEqual(patch.hint.tensor()[0, 64, :, 0].tolist(), [0, 0, 0, 1, 1, 1])

    def test_inpaint_only_keeps_the_rest_of_the_picture(self):
        unit = self.unit("inpaint_only", mask=True)
        p, script = self.process(), CONTROLNET.ControlNetForForgeOfficial()
        script.process(p, unit)
        script.process_before_every_sampling(p, unit, x=self.x, noise=self.x)
        unet = p.sd_model.forge_objects.unet
        latent = FakeVAE().encode(torch.cat([torch.from_numpy(self.picture / 255.0).float(),
                                             torch.ones(H * 16, W * 16, 1)], -1)[None])
        sigma, x = torch.tensor([0.25]), torch.full_like(self.x, 9.0)
        torch.manual_seed(0)
        noise = torch.randn_like(x)
        torch.manual_seed(0)
        mixed = unet.model_options["sampler_pre_cfg_function"][-1](unet.model, None, None, x, sigma, {})[3]
        # the drawn half is the sampler's; the rest is the picture with the noise a flow model expects at this step
        self.assertTrue(bool((mixed[:, :, :3] == 9.0).all()))
        self.assertTrue(torch.allclose(mixed[:, :, 3:], (0.75 * latent + 0.25 * noise)[:, :, 3:], atol=1e-4))
        kept = unet.model_options["sampler_post_cfg_function"][-1]({"denoised": x})
        self.assertTrue(torch.allclose(kept[:, :, 3:], latent[:, :, 3:], atol=1e-4))
        made = types.SimpleNamespace(images=[torch.zeros(3, H * 16, W * 16)])
        script.postprocess_batch_list(p, made, unit)
        picture = torch.from_numpy(self.picture / 255.0).float().movedim(-1, 0)
        self.assertTrue(torch.allclose(made.images[0][:, -16:], picture[:, -16:], atol=1e-3))
        self.assertEqual(made.images[0][:, :16].abs().max(), 0)

    def test_an_inpaint_unit_without_a_mask(self):
        p, _ = self.run_units(self.unit("inpaint_only"))
        self.assertEqual(registered(p.sd_model.forge_objects.unet), [])
        self.assertIn("no mask", next(iter(p.comments)))

    def test_control_and_inpaint_units(self):
        p, _ = self.run_units(self.unit(), self.unit("inpaint_only", mask=True))
        patches = registered(p.sd_model.forge_objects.unet)
        self.assertEqual(len(patches), 1)
        self.assertIsNotNone(patches[0].hint.control)
        self.assertIsNotNone(patches[0].hint.source)

    def test_hires_pass(self):
        p = self.process(hires=True)
        unit = self.unit(hr_option="Both")
        script = CONTROLNET.ControlNetForForgeOfficial()
        script.process(p, unit)
        first = p.sd_model.forge_objects.unet
        for scale, hr in ((1, False), (2, True)):
            p.is_hr_pass, p.sd_model.forge_objects.unet = hr, first
            x = torch.randn(1, 64, H * scale, W * scale)
            script.process_before_every_sampling(p, unit, x=x, noise=x, c=None, uc=None)
            self.assertEqual(registered(p.sd_model.forge_objects.unet)[0].hint.size, (H * scale, W * scale))
            self.assertFalse(torch.equal(self.sample(p, x), self.base(x.clone(), torch.tensor([0.5]), self.context)))
        self.assertEqual(p.comments, {})

    def test_control_mode_says_it_does_nothing(self):
        p, _ = self.run_units(self.unit(control_mode="My prompt is more important"))
        self.assertIn("Control Mode", next(iter(p.comments)))

    def test_another_checkpoint_is_left_alone(self):
        p = self.process()
        p.sd_model.forge_objects.unet.model.diffusion_model = torch.nn.Linear(1, 1)
        script, unit = CONTROLNET.ControlNetForForgeOfficial(), self.unit()
        script.process(p, unit)
        script.process_before_every_sampling(p, unit, x=self.x)
        self.assertEqual(registered(p.sd_model.forge_objects.unet), [])
        self.assertIn("Qwen-Image 2.1 checkpoint", next(iter(p.comments)))

    def test_zimage_units(self):
        """The same units with the Z-Image files: 8 pixels to a latent pixel, and gray for what is not given."""
        base = test_zimage.base_model()
        x, context = torch.randn(1, 16, H * 2, W * 2), torch.randn(1, 5, 24)
        script = CONTROLNET.ControlNetForForgeOfficial()

        def run(*units):
            p = self.process(base=base, vae=FakeVAE(8, 16, 3))
            for unit in units:
                unit.model = "zimage"
            script.process(p, *units)
            script.process_before_every_sampling(p, *units, x=x, noise=x)
            unet = p.sd_model.forge_objects.unet
            options = {**unet.model_options["transformer_options"], "sigmas": torch.tensor([0.5])}
            with torch.inference_mode():
                return p, hooks.runs(unet), base(x.clone(), torch.tensor([0.5]), context, transformer_options=options)

        plain = run()[2]
        p, runs, out = run(self.unit())
        self.assertEqual((len(runs), p.comments), (1, {}))
        self.assertFalse(torch.equal(out, plain))
        self.assertTrue(torch.allclose(runs[0].hint.tensor()[:, 17:], torch.tensor(0.5), atol=1e-2))
        both = run(self.unit(), self.unit("inpaint_only", mask=True))[1]
        self.assertEqual(len(both), 1)
        self.assertEqual(both[0].hint.tensor()[0, 16, :, 0].tolist(), [0] * 6 + [1] * 6)
        self.assertEqual(len(run(self.unit(), self.unit(weight=0.5))[1]), 2)
        # the Qwen-Image 2.1 model is not touched by it
        p, _ = self.run_units(self.unit())
        self.assertEqual(hooks.runs(p.sd_model.forge_objects.unet), [])


if __name__ == "__main__":
    unittest.main()
