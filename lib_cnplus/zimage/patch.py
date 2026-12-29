"""The Z-Image control branch next to the base model. Follows ComfyUI's ZImageControlPatch."""

import torch
from backend.utils import fp16_fix, pad_to_patch_size

from .. import hooks
from ..patching import ControlRun


class ZImageRun(ControlRun):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spacing = 1
        self.stream = self.first_input = None
        self.picture_rows = 0

    def register(self, unet) -> None:
        model = unet.model.diffusion_model
        if model.dim != self.branch.dim:
            raise ValueError(f"this ControlNet is {self.branch.dim} wide and the model is {model.dim}: they do not fit")
        self.spacing = round(len(model.layers) / len(self.branch.control_layers))
        hooks.attach(model.noise_refiner, "refiner")
        hooks.attach(model.layers, "main")
        hooks.add_run(unet, self)

    def after_block(self, kind, index, args, output, transformer_options):
        x, _, pe, vec = args[:4]
        if kind == "refiner":
            if index == 0:
                self._begin(x, pe, vec, transformer_options)
            if not self.active:
                return output
            # the picture's rows, then padding
            rows = self.stream.shape[1]
            skip, self.stream = self.branch.refiner_step(index, self.stream, self.first_input[:, :rows], pe[:, :rows],
                                                         vec)
            self.first_input = None if index else self.first_input
            return output if skip is None else self._add(output, skip, 0)
        if not self.active:
            return output
        # the prompt's rows come first here
        prompt, rows = x.shape[1] - self.picture_rows, self.stream.shape[1]
        layers = self.branch.control_layers
        number = index // self.spacing
        if index % self.spacing or number >= len(layers):
            return output
        skip, self.stream = layers[number].step(self.stream, x[:, prompt:prompt + rows], pe[:, prompt:prompt + rows],
                                                vec)
        output = self._add(output, skip, prompt)
        if number == len(layers) - 1:
            self.active, self.stream = False, None
        return output

    def _begin(self, x, pe, vec, transformer_options):
        self.stream, self.first_input, self.picture_rows = None, x, x.shape[1]
        self.active = self.in_range(transformer_options)
        height, width = self.hint.size
        rows = -(-height // 2) * -(-width // 2)
        # the base model pads the picture to a multiple of 32 rows
        if self.active and not rows <= x.shape[1] < rows + 32:
            self.active = False
            self.warn_size()
        if self.active:
            hint = pad_to_patch_size(self.rows(self.hint.tensor(), x.shape[0], x), (2, 2))
            self.stream = self.branch.embed(hint, pe[:, :rows], vec)

    def _add(self, output, skip, start):
        if self.region is not None:
            region = pad_to_patch_size(self.rows(self.region, output.shape[0], output), (2, 2))
            skip = skip * torch.nn.functional.avg_pool2d(region, 2).flatten(2).transpose(1, 2)
        output[:, start:start + skip.shape[1]] += skip * self.strength
        return fp16_fix(output)
