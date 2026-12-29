"""For the models whose Forge Neo code has no patch points: PyTorch hooks on their blocks. They stay on the model and
do nothing unless the generation's transformer_options, which every block receives, carry runs of this extension."""

from functools import partial

KEY = "controlnet_plus"


def runs(unet) -> list:
    return unet.model_options["transformer_options"].get(KEY, [])


def add_run(unet, run) -> None:
    options = unet.model_options["transformer_options"]
    options[KEY] = [*options.get(KEY, []), run]


def _after(kind, index, module, args, kwargs, output):
    options = kwargs.get("transformer_options", {})
    for run in options.get(KEY, ()):
        output = run.after_block(kind, index, args, output, options)
    return output


def attach(blocks, kind) -> None:
    """run.after_block(kind, index, args, output, transformer_options) after each of these blocks."""
    for index, block in enumerate(blocks):
        if not getattr(block, "_controlnet_plus", False):
            block._controlnet_plus = True
            block.register_forward_hook(partial(_after, kind, index), with_kwargs=True)
