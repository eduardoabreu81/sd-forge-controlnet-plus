"""Krea 2 control LoRAs on Forge Neo's own model."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import forge_env  # noqa: F401
import torch
from backend.args import dynamic_args
from backend.nn.krea import SingleStreamDiT
from reference import ostris_krea2_edit as ostris
from safetensors.torch import save_file
from tiny import build, patcher_for

from lib_cnplus import hooks, lora, reference
from lib_cnplus.krea.forward import KreaRun, attach, reference_memory, release
from lib_cnplus.krea.patcher import KreaDepthLora, KreaPoseLora

SIZE = dict(features=64, tdim=32, txtdim=32, heads=2, kvheads=1, multiplier=2, layers=3, txtlayers=3, txtheads=2,
            txtkvheads=2)
H, W, TEXT = 6, 8, 5
LAYERS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.gate", "mlp.up", "mlp.down")


def base_model():
    return build(SingleStreamDiT, scale=0.1, **SIZE)


def lora_tensors(model, down, up, prefix="", seed=3, rank=4):
    g, tensors = torch.Generator().manual_seed(seed), {}
    for i in range(SIZE["layers"]):
        for name in LAYERS:
            out, into = model.get_submodule(f"blocks.{i}.{name}").weight.shape
            tensors[f"{prefix}blocks.{i}.{name}.{down}"] = torch.randn(rank, into, generator=g) * 0.1
            tensors[f"{prefix}blocks.{i}.{name}.{up}"] = torch.randn(out, rank, generator=g) * 0.1
    return tensors


def merged(tensors, down, up, prefix="", strength=1.0):
    """The model with the LoRA added by hand."""
    model = base_model()
    with torch.no_grad():
        for i in range(SIZE["layers"]):
            for name in LAYERS:
                key = f"{prefix}blocks.{i}.{name}"
                model.get_submodule(f"blocks.{i}.{name}").weight += strength * (
                    tensors[f"{key}.{up}"] @ tensors[f"{key}.{down}"])
    return model


class FakeVAE:
    """8 pixels to 1, 16 channels, with a frame dimension."""

    first_stage_model = types.SimpleNamespace(process_in=lambda x: x * 2 - 1)

    def encode(self, pixels):
        assert pixels.shape[-1] == 3
        small = torch.nn.functional.avg_pool2d(pixels.movedim(-1, 1), 8)
        return small.mean(1, keepdim=True).repeat(1, 16, 1, 1).unsqueeze(2)


class Engine:
    def __init__(self, model, vision=True):
        self.forge_objects = types.SimpleNamespace(unet=patcher_for(model, "krea/Krea-2-Raw"), vae=FakeVAE(),
                                                   clip=types.SimpleNamespace(patcher=None))
        self.forge_objects.unet.model.predictor = types.SimpleNamespace(percent_to_sigma=lambda p: 1 - p)
        self.ini_latent, self.ref_latents, self.calls = "the img2img picture", [], []
        encoder = types.SimpleNamespace(transformer=types.SimpleNamespace(visual=object() if vision else None))
        outer = self

        class Text:
            vision_block, text_encoder = "<image>", encoder

            def __call__(self, prompt, images=()):
                outer.calls.append((self.vision_block * len(images) + prompt[0], [tuple(i.shape) for i in images]))

        self.text_processing_engine_qwen = Text()


class Process:
    def __init__(self, engine):
        self.sd_model, self.is_hr_pass, self.iteration, self.comments = engine, False, 0, []

    def comment(self, text):
        self.comments.append(text)

    def clear_prompt_cache(self):
        pass


class Krea(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(lora._FILES.clear)
        load = mock.patch("lib_cnplus.krea.patcher.memory_management.load_model_gpu", lambda *a: None)
        load.start()
        self.addCleanup(load.stop)
        reference._encoded = reference._undo = None
        dynamic_args.reset()
        self.addCleanup(dynamic_args.reset)
        self.model = base_model()
        g = torch.Generator().manual_seed(9)
        self.x = torch.randn(2, 16, 1, H, W, generator=g)
        self.context = torch.randn(2, TEXT, SIZE["txtlayers"], SIZE["txtdim"], generator=g)
        self.sigma = torch.tensor([0.6, 0.6])
        self.image = torch.rand(1, 3, H * 8, W * 8, generator=g)
        self.latent = FakeVAE.first_stage_model.process_in(FakeVAE().encode(self.image.movedim(1, -1))).squeeze(2)

    def save(self, tensors, name):
        path = str(Path(self.folder.name) / name)
        save_file(tensors, path)
        return path

    def sample(self, unet, x=None, sigma=0.6):
        """The model with the weights the way Forge writes them when it loads it."""
        for key in unet.patches:
            unet.patch_weight_to_device(key)
        x = self.x if x is None else x
        sigma = torch.full((x.shape[0],), sigma)
        options = {**unet.model_options["transformer_options"], "sigmas": sigma}
        with torch.inference_mode():
            out = self.model(x.clone(), sigma, self.context[:x.shape[0]].clone(), transformer_options=options)
        for key, value in unet.backup.items():
            with torch.no_grad():
                self.model.get_submodule(key.removeprefix("diffusion_model.").rpartition(".")[0]).weight.copy_(
                    getattr(value, "weight", value))
        unet.backup.clear()
        return out


def ostris_forward(model, x, sigma, context, references):
    """His nodes with kv_cache on, as the LoRA's author's workflow has them."""
    model._unpack_context = lambda context: context
    with torch.inference_mode():
        seen = ostris._precompute_ref_kv(model, x.clone(), sigma, references, {})
        return ostris._forward_with_cached_refs(model, x.clone(), sigma, context.clone(), seen, {})


class Pose(Krea):
    KEYS = "lora_A.weight", "lora_B.weight", "diffusion_model."

    def setUp(self):
        super().setUp()
        self.tensors = lora_tensors(self.model, *self.KEYS)
        self.path = self.save(self.tensors, "krea2_turbo_openpose_controlnet.safetensors")

    def unit(self, process, strength=1.0):
        patcher = KreaPoseLora.try_build_from_state_dict(self.tensors, self.path)
        patcher.process_after_running_preprocessors(process, types.SimpleNamespace(control_cond=self.image))
        patcher.strength, patcher.start_percent, patcher.end_percent = strength, 0.0, 1.0
        return patcher

    def test_the_forward_matches_ostris(self):
        for x in (self.x, torch.randn(2, 16, 1, 5, 7)):  # an odd size is padded
            references = [torch.randn(1, 16, H, W), torch.randn(1, 16, 4, 4)]
            expected = ostris_forward(self.model, x, self.sigma, self.context, references)
            unet = patcher_for(self.model)
            attach(self.model)
            for r in references:
                hooks.add_run(unet, KreaRun(reference=r))
            got = self.sample(unet, x)
            self.assertTrue(torch.allclose(got, expected, atol=1e-4), float((got - expected).abs().max()))
            # the format without kv_cache is another one: with a real model, it gives dark spots
            with torch.inference_mode():
                joint = ostris._forward_with_refs(self.model, x.clone(), self.sigma, self.context.clone(), references, {})
            self.assertGreater((joint - expected).abs().max(), 20 * (got - expected).abs().max())
            # and it is not what Forge's own edit mode makes of the same pictures
            dynamic_args.ref_latents = references
            self.assertFalse(torch.allclose(self.sample(patcher_for(self.model), x), expected, atol=1e-2))
            dynamic_args.ref_latents = []

    def test_a_unit(self):
        plain = self.sample(patcher_for(self.model))
        for strength in (1.0, 0.6):
            engine = Engine(self.model)
            process = Process(engine)
            self.unit(process, strength).process_before_every_sampling(process, self.image, None, x=self.x)
            self.assertEqual(process.comments, [])
            by_hand = merged(self.tensors, *self.KEYS, strength=strength)
            expected = ostris_forward(by_hand, self.x, self.sigma, self.context, [self.latent])
            got = self.sample(engine.forge_objects.unet)
            self.assertTrue(torch.allclose(got, expected, atol=1e-4), float((got - expected).abs().max()))
            self.assertGreater((got - plain).abs().max(), 1e-2)
        # nothing is left for the next generation, and Forge's forward is the one that runs
        self.assertTrue(torch.equal(self.sample(patcher_for(self.model)), plain))

    def test_the_reference_goes_through_the_blocks_once(self):
        unet = patcher_for(self.model)
        attach(self.model)
        run = KreaRun(reference=self.latent)
        hooks.add_run(unet, run)
        first = self.sample(unet)
        seen = run.seen
        self.assertEqual(len(seen), SIZE["layers"])
        # what Forge is asked to leave free: 16 bits a number, these are 32
        self.assertEqual(sum(t.nbytes for pair in seen for t in pair), 2 * reference_memory(self.model, self.latent))
        self.assertTrue(torch.equal(self.sample(unet), first))
        self.assertIs(run.seen, seen)
        # one picture of the batch alone: the same set of keys and values
        self.assertTrue(torch.allclose(self.sample(unet, self.x[:1]), first[:1], atol=1e-4))
        self.assertIs(run.seen, seen)
        release(unet)
        self.assertIsNone(run.seen)
        self.assertTrue(torch.equal(self.sample(unet), first))

    def test_the_prompt(self):
        engine = Engine(self.model)
        process = Process(engine)
        self.unit(process)
        reference.activate(process)
        engine.get_learned_conditioning(["a dancer"])
        self.assertEqual(engine.calls, [("Picture 1: <image>a dancer", [(1, H * 8, W * 8, 3)])])
        self.assertEqual(engine.text_processing_engine_qwen.vision_block, "<image>")
        self.assertIsNone(engine.ini_latent)

    def test_its_prompts_are_not_encoded_in_a_group(self):
        option = "deferred_sampling_group_size"
        for labels, expected in (({option: None}, {option: 1}), ({}, {})):  # an older Forge Neo does not have it
            process = Process(Engine(self.model))
            process.override_settings = {}
            shared = types.SimpleNamespace(opts=types.SimpleNamespace(data_labels=labels))
            with mock.patch.dict(sys.modules, {"modules.shared": shared}):
                self.unit(process)
            self.assertEqual(process.override_settings, expected)

    def test_another_extension_on_the_class(self):
        """krea2-edit-forge-neo replaces the class's forward: it is the one that runs without a unit."""
        attach(self.model)
        with mock.patch.object(SingleStreamDiT, "forward", lambda self, x, *a, **k: "edit"):
            with torch.inference_mode():
                self.assertEqual(self.model(self.x, self.sigma, self.context, transformer_options={}), "edit")

    def test_a_text_encoder_without_vision(self):
        process = Process(Engine(self.model, vision=False))
        self.unit(process)
        self.assertIn("no vision part", process.comments[0])
        self.assertIsNone(reference.of(process))

    def test_other_files_are_not_taken(self):
        for keys in (["diffusion_model.layers.0.proj.q.lora_A.weight"], ["blocks.0.attn.wq.weight"],
                     ["diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight"]):
            self.assertIsNone(KreaPoseLora.try_build_from_state_dict(dict.fromkeys(keys), "x"))


class Depth(Krea):
    KEYS = "A", "B"

    def setUp(self):
        super().setUp()
        g = torch.Generator().manual_seed(4)
        self.tensors = lora_tensors(self.model, *self.KEYS)
        self.tensors["first.weight"] = torch.randn(SIZE["features"], 128, generator=g) * 0.1
        self.tensors["first.bias"] = torch.randn(SIZE["features"], generator=g) * 0.1
        self.path = self.save(self.tensors, "depth-control-lora.safetensors")

    def run_unit(self, image=None, strength=1.0, start=0.0, end=1.0, x=None, mask=None):
        engine = Engine(self.model)
        process = Process(engine)
        patcher = KreaDepthLora.try_build_from_state_dict(self.tensors, self.path)
        patcher.strength, patcher.start_percent, patcher.end_percent = strength, start, end
        patcher.process_before_every_sampling(process, self.image if image is None else image, mask,
                                              x=self.x if x is None else x)
        return engine.forge_objects.unet, process

    def by_hand(self, latent, x=None, strength=1.0, sigma=0.6):
        """The author's surgery on Forge's own model: a 128-wide input layer, and its forward on the noisy and the
        control channels side by side, which gives the same tokens as joining them afterwards."""
        x = self.x if x is None else x
        model = merged(self.tensors, *self.KEYS, strength=strength)
        first = torch.nn.Linear(128, SIZE["features"])
        first.weight.data, first.bias.data = self.tensors["first.weight"].clone(), self.tensors["first.bias"].clone()
        model.first = first
        latent = latent.repeat(x.shape[0] // latent.shape[0], 1, 1, 1).unsqueeze(2)
        with torch.inference_mode():
            return model(torch.cat((x, latent), dim=1), torch.full((x.shape[0],), sigma),
                         self.context[:x.shape[0]].clone())

    def test_a_unit(self):
        for strength in (1.0, 0.6):
            unet, process = self.run_unit(strength=strength)
            self.assertEqual(process.comments, [])
            got, expected = self.sample(unet), self.by_hand(self.latent, strength=strength)
            self.assertTrue(torch.allclose(got, expected, atol=1e-5), float((got - expected).abs().max()))
        self.assertFalse(torch.allclose(got, self.sample(patcher_for(self.model)), atol=1e-2))

    def test_odd_sizes(self):
        x = torch.randn(1, 16, 1, 5, 7)
        unet, _ = self.run_unit(image=torch.rand(1, 3, 40, 56), x=x)
        self.assertEqual(self.sample(unet, x).shape, x.shape)

    def test_a_control_image_per_picture(self):
        pair = torch.cat([self.image, 1 - self.image])
        together = self.sample(self.run_unit(image=pair)[0])
        latents = torch.cat([FakeVAE.first_stage_model.process_in(FakeVAE().encode(i[None].movedim(1, -1))).squeeze(2)
                             for i in pair])
        self.assertTrue(torch.allclose(together, self.by_hand(latents), atol=1e-5))

    def test_steps(self):
        """Outside its steps, the model's own input layer is back; the LoRA stays, as its author's nodes do."""
        unet, process = self.run_unit(end=0.5)
        self.assertEqual(process.comments, [])
        self.assertTrue(torch.allclose(self.sample(unet, sigma=0.6), self.by_hand(self.latent), atol=1e-5))
        only_lora = merged(self.tensors, *self.KEYS)
        sigma = torch.full((2,), 0.4)
        with torch.inference_mode():
            expected = only_lora(self.x.clone(), sigma, self.context.clone())
        self.assertTrue(torch.allclose(self.sample(unet, sigma=0.4), expected, atol=1e-5))

    def test_with_a_pose_unit(self):
        unet, _ = self.run_unit()
        depth = self.sample(unet)
        hooks.add_run(unet, KreaRun(reference=self.latent))
        self.assertFalse(torch.allclose(self.sample(unet), depth, atol=1e-3))

    def test_files_and_messages(self):
        self.assertIsNone(KreaPoseLora.try_build_from_state_dict(self.tensors, "x"))
        renamed = {f"diffusion_model.{k}".replace(".A", ".lora_A.weight").replace(".B", ".lora_B.weight"): v
                   for k, v in self.tensors.items()}
        self.assertIsNone(KreaPoseLora.try_build_from_state_dict(renamed, "x"))
        self.assertIsNotNone(KreaDepthLora.try_build_from_state_dict(renamed, "x"))
        mine, theirs = KreaDepthLora.split(self.tensors)[0], KreaDepthLora.split(renamed)[0]
        self.assertEqual(set(mine), set(theirs))
        pose = lora_tensors(self.model, *Pose.KEYS)
        self.assertIsNone(KreaDepthLora.try_build_from_state_dict(pose, "x"))
        self.tensors["first.weight"] = torch.randn(SIZE["features"], 192)
        self.path = self.save(self.tensors, "wider.safetensors")
        unet, process = self.run_unit(mask=torch.ones(1, 1, 8, 8))
        self.assertEqual(hooks.runs(unet), [])
        self.assertIn("input layer takes 192", process.comments[1])


if __name__ == "__main__":
    unittest.main()
