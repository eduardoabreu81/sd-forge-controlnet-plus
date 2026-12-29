"""MOSS-Image control LoRAs on Forge Neo's own model and engine code, with a stand-in for the text encoder."""

import os
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import forge_env  # noqa: F401
import torch
from backend.args import dynamic_args
from backend.nn.moss_image import MOSSImage as Model
from safetensors.torch import save_file
from tiny import build, patcher_for

from lib_cnplus import lora, reference
from lib_cnplus.moss.patcher import METHOD, MossControlLora

DIM, HEADS, FFN, LAYERS, TEXT = 64, 2, 96, 3, 24
H, W = 4, 6
OUT = {"q": DIM, "k": DIM, "v": DIM, "o": DIM, "ffn_up_gate": 2 * FFN, "ffn_down": DIM}


def base_model():
    return build(Model, dim=DIM, ffn_dim=FFN, num_heads=HEADS, num_layers=LAYERS, text_dim=TEXT)


def lora_file(path, seed=3, rank=4):
    """The names and the layout of thedeoxen's files."""
    g, tensors = torch.Generator().manual_seed(seed), {}
    for i in range(LAYERS):
        for name, out in OUT.items():
            into = FFN if name == "ffn_down" else DIM
            tensors[f"diffusion_model.layers.{i}.proj.{name}.lora_A.weight"] = torch.randn(rank, into, generator=g) * 0.1
            tensors[f"diffusion_model.layers.{i}.proj.{name}.lora_B.weight"] = torch.randn(out, rank, generator=g) * 0.1
    save_file(tensors, path)
    return tensors


class FakeVAE:
    """FLUX.2's: 16 pixels to 1; the small one has fewer channels than the model."""

    first_stage_model = types.SimpleNamespace(process_in=lambda x: x)

    def encode(self, pixels):
        assert pixels.shape[-1] == 3
        small = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), 16)
        return small.repeat(1, 32, 1, 1)


class Engine:
    """The parts of Forge's MOSSImage engine that take part, on the real method."""

    def __init__(self, model, vision=True):
        from backend.diffusion_engine.moss_image import MOSSImage

        self.unet = patcher_for(model, "OpenMOSS-Team/MOSS-Image-SFT")
        self.forge_objects = types.SimpleNamespace(unet=self.unet, vae=FakeVAE(), clip=types.SimpleNamespace(
            patcher=None))
        self.model_config = types.SimpleNamespace(latent_format=types.SimpleNamespace(latent_channels=128))
        self.has_vision, self.ref_latents, self.ini_latent = vision, [], None
        self.calls = []
        self.encode_vision = types.MethodType(MOSSImage.encode_vision, self)

    def text_processing_engine_qwen(self, prompt, images=()):
        self.calls.append((prompt, [tuple(i.shape) for i in images]))
        return [torch.full((3, TEXT), float(len(images)))]

    def get_learned_conditioning(self, prompt):
        return self.text_processing_engine_qwen(prompt)


class Process:
    def __init__(self, engine, hires=False):
        self.sd_model, self.is_hr_pass, self.iteration, self.comments, self.cleared = engine, False, 0, [], 0

    def comment(self, text):
        self.comments.append(text)

    def clear_prompt_cache(self):
        self.cleared += 1


class Moss(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(lora._FILES.clear)
        self.path = str(Path(self.folder.name) / "moss_image_sft_pose_control_lora.safetensors")
        self.tensors = lora_file(self.path)
        for target, value in (("load_model_gpu", lambda *a: None),):
            patch = mock.patch(f"lib_cnplus.moss.patcher.memory_management.{target}", value)
            patch.start()
            self.addCleanup(patch.stop)
        reference._encoded = reference._undo = None
        dynamic_args.reset()
        self.addCleanup(dynamic_args.reset)
        self.model = base_model()
        g = torch.Generator().manual_seed(9)
        self.x = torch.randn(2, 128, H, W, generator=g)
        self.context = torch.randn(2, 5, TEXT, generator=g)
        self.sigma = torch.tensor([0.6, 0.6])
        self.image = torch.rand(1, 3, H * 16, W * 16, generator=g)

    def unit(self, process, image=None, strength=1.0, path=None):
        patcher = MossControlLora.try_build_from_state_dict(self.tensors, path or self.path)
        patcher.process_after_running_preprocessors(process, types.SimpleNamespace(
            control_cond=self.image if image is None else image))
        patcher.strength, patcher.start_percent, patcher.end_percent = strength, 0.0, 1.0
        return patcher

    def sample(self, unet, x=None):
        """The model with the weights the way Forge writes them when it loads it."""
        for key in unet.patches:
            unet.patch_weight_to_device(key)
        x = self.x if x is None else x
        with torch.inference_mode():
            out = self.model(x.clone(), self.sigma[:x.shape[0]], self.context[:x.shape[0]],
                             transformer_options=unet.model_options["transformer_options"])
        for key, value in unet.backup.items():
            weight = getattr(value, "weight", value)
            with torch.no_grad():
                self.model.get_submodule(key.removeprefix("diffusion_model.").rpartition(".")[0]).weight.copy_(weight)
        unet.backup.clear()
        return out

    def expected(self, latent, strength):
        """The LoRA added by hand and the reference given by hand."""
        model = base_model()
        with torch.no_grad():
            for key in {k.rsplit(".lora_", 1)[0] for k in self.tensors}:
                a, b = self.tensors[f"{key}.lora_A.weight"], self.tensors[f"{key}.lora_B.weight"]
                model.get_submodule(key.removeprefix("diffusion_model.")).weight += strength * (b @ a)
        dynamic_args.ref_latents, dynamic_args.moss_reference_method, dynamic_args.moss_ref_kv = [latent], METHOD, None
        with torch.inference_mode():
            out = model(self.x.clone(), self.sigma, self.context)
        dynamic_args.reset()
        return out

    def test_the_lora_and_the_control_reach_the_model(self):
        latent = FakeVAE().encode(self.image.movedim(1, -1))
        latent = torch.nn.functional.pad(latent, (0, 0, 0, 0, 0, 32))
        plain = self.sample(patcher_for(self.model))
        for strength in (1.0, 0.7):
            expected = self.expected(latent, strength)
            engine = Engine(self.model)
            process = Process(engine)
            unit = self.unit(process, strength=strength)
            unit.process_before_every_sampling(process, self.image, None, x=self.x)
            self.assertEqual(process.comments, [])
            got = self.sample(engine.forge_objects.unet)
            self.assertTrue(torch.allclose(got, expected, atol=1e-4), float((got - expected).abs().max()))
            self.assertGreater((got - plain).abs().max(), 1e-2)
            dynamic_args.reset()
        self.assertTrue(torch.equal(self.sample(patcher_for(self.model)), plain))

    def test_both_prompts_see_the_control_image(self):
        engine = Engine(self.model)
        process = Process(engine)
        self.unit(process, image=torch.rand(1, 3, 1024, 768))
        reference.activate(process)
        for prompt in (["blurry"], ["a dancer"]):
            engine.get_learned_conditioning(prompt)
        # 384x384 pixels at most, with the picture's shape
        self.assertEqual(engine.calls, [(["blurry"], [(1, 443, 333, 3)]), (["a dancer"], [(1, 443, 333, 3)])])

    def test_prompts_kept_by_forge(self):
        engine = Engine(self.model)
        plain, first, second = Process(engine), Process(engine), Process(engine)
        reference.activate(plain)
        self.assertEqual(plain.cleared, 0)
        self.unit(first)
        for iteration in (0, 1):  # two batches, one text encoding
            first.iteration = iteration
            reference.activate(first)
        self.assertEqual(first.cleared, 1)
        self.unit(second)  # the same picture again
        reference.activate(second)
        self.assertEqual(second.cleared, 0)
        other = Process(engine)
        self.unit(other, image=1 - self.image)
        reference.activate(other)
        self.assertEqual(other.cleared, 1)
        reference.activate(plain)  # and none: Forge's own method is back
        self.assertEqual(plain.cleared, 1)
        self.assertNotIn("get_learned_conditioning", engine.__dict__)
        engine.get_learned_conditioning(["a dancer"])
        self.assertEqual(engine.calls[-1], (["a dancer"], []))

    def test_hires_pass_gets_the_control_at_its_size(self):
        engine = Engine(self.model)
        process = Process(engine)
        unit = self.unit(process)
        unit.process_before_every_sampling(process, self.image, None, x=self.x)
        self.assertEqual([tuple(r.shape) for r in dynamic_args.ref_latents], [(1, 128, H, W)])
        dynamic_args.moss_ref_kv = "from the first pass"
        process.is_hr_pass = True
        big = torch.rand(1, 3, H * 32, W * 32)
        unit.process_before_every_sampling(process, big, None, x=torch.randn(1, 128, H * 2, W * 2))
        self.assertEqual([tuple(r.shape) for r in dynamic_args.ref_latents], [(1, 128, H * 2, W * 2)])
        self.assertIsNone(dynamic_args.moss_ref_kv)
        # a unit for the first pass only: the second one has no control left over
        process.iteration = 1
        reference.start_pass(process)
        self.assertEqual(dynamic_args.ref_latents, [])

    def test_two_units_and_pictures_of_imagestitch(self):
        engine = Engine(self.model)
        engine.ref_latents, engine.ini_latent = [torch.rand(1, 64, 64, 3)], "the img2img picture"
        process = Process(engine)
        other = str(Path(self.folder.name) / "moss_image_sft_depth_control_lora.safetensors")
        lora_file(other, seed=4)
        units = [self.unit(process), self.unit(process, image=1 - self.image, path=other)]
        with mock.patch("backend.misc.image_resize.resize_reference", lambda s, *a: s), \
                mock.patch("backend.diffusion_engine.moss_image.resize_reference", lambda s, *a: s):
            reference.activate(process)
            engine.get_learned_conditioning(["a dancer"])
            for unit in units:
                unit.process_before_every_sampling(process, self.image, None, x=self.x)
        self.assertEqual(len(engine.calls[0][1]), 3)
        self.assertEqual([tuple(r.shape[-2:]) for r in dynamic_args.ref_latents], [(H, W), (H, W), (4, 4)])
        self.assertIsNone(engine.ini_latent)
        patches = engine.forge_objects.unet.patches
        self.assertTrue(all(len(p) == 2 for p in patches.values()))
        self.assertEqual(len(patches), LAYERS * len(OUT))

    def test_the_same_generation_keeps_the_written_weights(self):
        def ids(strength):
            engine = Engine(self.model)
            engine.unet.patches_uuid = fixed
            process = Process(engine)
            self.unit(process, strength=strength).process_before_every_sampling(process, self.image, None, x=self.x)
            return engine.forge_objects.unet.patches_uuid

        fixed = patcher_for(self.model).patches_uuid
        self.assertEqual(ids(1.0), ids(1.0))
        self.assertNotEqual(ids(1.0), ids(0.5))
        self.assertNotEqual(ids(1.0), fixed)

    def test_messages(self):
        blind = Process(Engine(self.model, vision=False))
        unit = self.unit(blind)
        self.assertIn("Reference Method", blind.comments[0])
        self.assertIsNone(reference.of(blind))
        before = blind.sd_model.forge_objects.unet
        unit.process_before_every_sampling(blind, self.image, None, x=self.x)
        self.assertIs(blind.sd_model.forge_objects.unet, before)

        process = Process(Engine(self.model))
        unit = self.unit(process)
        unit.end_percent = 0.5
        unit.process_before_every_sampling(process, self.image, torch.ones(1, 1, 8, 8), x=self.x)
        self.assertEqual([bool(re.search(word, text)) for word, text in zip(("mask", "Ending"), process.comments)],
                         [True, True])

        other = Process(Engine(torch.nn.Linear(1, 1)))
        unit = self.unit(other)
        unit.process_before_every_sampling(other, self.image, None, x=self.x)
        self.assertIn("only works with a MOSS-Image checkpoint", other.comments[0])

    def test_other_files_are_not_taken(self):
        for keys in (["diffusion_model.blocks.0.attn.wq.lora_A.weight"], ["control_img_in.weight"],
                     ["layers.0.proj.q.weight"], ["lllite_dit.x"]):
            self.assertIsNone(MossControlLora.try_build_from_state_dict(dict.fromkeys(keys), "x"))
        self.assertTrue(os.path.exists(self.path))


if __name__ == "__main__":
    unittest.main()
