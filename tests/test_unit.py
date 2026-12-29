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
from modules_forge.shared import supported_control_models, supported_preprocessors
from test_qwen21 import H, W, base_model, branch, patcher_for
import test_krea
import test_moss
import test_zimage

from lib_cnplus import hooks, loading, reference
from lib_cnplus.qwen21.patch import registered
from modules import script_loading

CONTROLNET = script_loading.load_module(os.path.join(forge_env.FORGE, "extensions-builtin", "sd_forge_controlnet",
                                                     "scripts", "controlnet.py"))
script_loading.load_module(os.path.join(forge_env.FORGE, "extensions-builtin", "forge_preprocessor_inpaint", "scripts",
                                        "preprocessor_inpaint.py"))
PLUS = script_loading.load_module(str(forge_env.ROOT / "scripts" / "controlnet_plus.py"))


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

    def test_batch_prompt_encoding(self):
        try:
            from modules import conditioning_batch, shared
        except ImportError:
            self.skipTest("this Forge Neo has no Batch Prompt Encoding")
        p = self.process()
        p.is_hr_pass, p.refiner_checkpoint, p.override_settings = False, None, {}
        with mock.patch.dict(shared.opts.data, deferred_sampling_group_size=4):
            self.assertEqual(conditioning_batch.group_size(p), 4)
            reference.encode_alone(p)
            self.assertEqual(conditioning_batch.group_size(p), 1)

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
        picture = torch.from_numpy(self.picture / 255.0).float().movedim(-1, 0)
        for channels in (3, 4):  # Qwen-Image 2.1's pictures have an alpha
            made = types.SimpleNamespace(images=[torch.zeros(channels, H * 16, W * 16)])
            script.postprocess_batch_list(p, made, unit)
            self.assertEqual(made.images[0].shape[0], channels)
            self.assertTrue(torch.allclose(made.images[0][:3, -16:], picture[:, -16:], atol=1e-3))
            self.assertTrue(bool((made.images[0][3:, -16:] == 1).all()))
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

    def test_the_seven_moss_units(self):
        """Every file the way Forge runs a generation: process, process_batch, the prompts, then the sampling."""
        from backend.args import dynamic_args

        from lib_cnplus import lora, reference

        self.addCleanup(dynamic_args.reset)
        self.addCleanup(lora._FILES.clear)
        base = test_moss.base_model()
        load = mock.patch("lib_cnplus.moss.patcher.memory_management.load_model_gpu", lambda *a: None)
        load.start()
        self.addCleanup(load.stop)
        kinds = "pose", "depth", "canny", "lineart", "scribble", "normal", "segmentation"
        for kind in kinds:
            path = str(Path(self.folder.name) / f"moss_image_sft_{kind}_control_lora.safetensors")
            test_moss.lora_file(path, seed=len(kind))
            global_state.controlnet_filename_dict[Path(path).stem] = path
            for ours_first in (False, True):
                with self.subTest(kind=kind, ours_first=ours_first):
                    engine = test_moss.Engine(base)
                    engine.is_sdxl = False
                    p, unit = self.process(), self.unit()
                    p.__dict__.update(test_model=engine, iteration=0)
                    unit.model = Path(path).stem
                    controlnet, plus = CONTROLNET.ControlNetForForgeOfficial(), PLUS.ControlNetPlus()
                    plus.before_process(p)
                    controlnet.process(p, unit)
                    plus.process_batch(p)
                    engine.get_learned_conditioning(["a dancer"])
                    self.assertEqual(len(engine.calls[0][1]), 1)
                    x = torch.randn(1, 128, H, W)
                    steps = [lambda: controlnet.process_before_every_sampling(p, unit, x=x, noise=x),
                             lambda: plus.process_before_every_sampling(p, x=x, noise=x)]
                    for step in reversed(steps) if ours_first else steps:
                        step()
                    self.assertEqual([tuple(r.shape) for r in dynamic_args.ref_latents], [(1, 128, H, W)])
                    self.assertEqual(len(engine.forge_objects.unet.patches), test_moss.LAYERS * len(test_moss.OUT))
                    self.assertEqual(p.comments, {})
                    # the next one, without a unit, is Forge's alone
                    after = self.process()
                    after.__dict__["test_model"] = engine
                    plus.before_process(after)
                    plus.process_batch(after)
                    self.assertNotIn("get_learned_conditioning", engine.__dict__)
        self.assertIsNone(reference._encoded)

    def test_krea_units(self):
        """Pose and depth together, the way Forge runs a generation."""
        from backend.args import dynamic_args

        from lib_cnplus import lora

        self.addCleanup(dynamic_args.reset)
        self.addCleanup(lora._FILES.clear)
        load = mock.patch("lib_cnplus.krea.patcher.memory_management.load_model_gpu", lambda *a: None)
        load.start()
        self.addCleanup(load.stop)
        base = test_krea.base_model()
        pose = test_krea.lora_tensors(base, *test_krea.Pose.KEYS)
        depth = test_krea.lora_tensors(base, "A", "B", seed=5)
        depth["first.weight"], depth["first.bias"] = torch.randn(64, 128), torch.randn(64)
        for name, tensors in (("krea2_turbo_openpose_controlnet", pose), ("depth-control-lora", depth)):
            path = str(Path(self.folder.name) / f"{name}.safetensors")
            save_file(tensors, path)
            global_state.controlnet_filename_dict[name] = path
        engine = test_krea.Engine(base)
        engine.is_sdxl = False
        p, units = self.process(), [self.unit(), self.unit()]
        p.__dict__.update(test_model=engine, iteration=0)
        units[0].model, units[1].model = "krea2_turbo_openpose_controlnet", "depth-control-lora"
        controlnet, plus = CONTROLNET.ControlNetForForgeOfficial(), PLUS.ControlNetPlus()
        plus.before_process(p)
        controlnet.process(p, *units)
        plus.process_batch(p)
        engine.get_learned_conditioning(["a dancer"])
        # the depth map is not for the text encoder
        self.assertEqual(engine.calls[0][0], "Picture 1: <image>a dancer")
        x = torch.randn(1, 16, 1, H * 2, W * 2)
        controlnet.process_before_every_sampling(p, *units, x=x, noise=x)
        plus.process_before_every_sampling(p, x=x, noise=x)
        runs = hooks.runs(engine.forge_objects.unet)
        self.assertEqual([r.reference is None for r in runs], [False, True])
        self.assertEqual(p.comments, {})
        self.assertEqual(len(engine.forge_objects.unet.patches), 3 * len(test_krea.LAYERS))

    def test_entry_point(self):
        self.assertTrue(PLUS.ENABLED)
        self.assertEqual([c.__name__ for c in supported_control_models[:5]],
                         ["KreaDepthLora", "KreaPoseLora", "MossControlLora", "ZImageControlPatcher", "QwenImage21ControlPatcher"])
        openpose = types.SimpleNamespace(name="openpose", tags=["OpenPose"], model_filename_filters=["openpose"])
        with mock.patch.dict(supported_preprocessors, {"openpose": openpose}), mock.patch.object(
                global_state, "controlnet_names", ["None", "moss_image_sft_pose_control_lora"]):
            global_state.get_sorted_preprocessors.cache_clear()
            PLUS.list_pose_files()
            self.assertIn("moss_image_sft_pose_control_lora", global_state.get_filtered_controlnet_names("OpenPose"))
        global_state.get_sorted_preprocessors.cache_clear()


if __name__ == "__main__":
    unittest.main()
