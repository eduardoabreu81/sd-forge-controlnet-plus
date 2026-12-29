"""The LoRA of a control unit, on the diffusion model of one generation."""

import os
import uuid
from collections import OrderedDict

_FILES: "OrderedDict[tuple, dict]" = OrderedDict()
KEPT = 3


def read(path) -> dict:
    """The tensors of a LoRA file; the last ones are kept, as Forge asks for them on every generation."""
    from backend.utils import load_torch_file

    stat = os.stat(path)
    key = os.path.normcase(os.path.abspath(path)), stat.st_mtime_ns, stat.st_size
    if key not in _FILES:
        while len(_FILES) >= KEPT:
            _FILES.popitem(last=False)
        _FILES[key] = load_torch_file(path)
    _FILES.move_to_end(key)
    return dict(_FILES[key])


def apply(unet, tensors: dict, path, strength: float):
    """(a clone of the unet with the LoRA, how many of its layers were found)."""
    from backend.args import dynamic_args
    from backend.patcher.lora import load_lora, model_lora_keys_unet

    patches, _ = load_lora(tensors, model_lora_keys_unet(unet.model))
    before, unet = unet.patches_uuid, unet.clone()
    found = unet.add_patches(filename=str(path), patches=patches, strength_patch=strength,
                             online_mode=dynamic_args.online_lora or False)
    # the same LoRA on the same model has the same id, so Forge does not write the weights again every time
    unet.patches_uuid = uuid.uuid5(before, f"{path}|{os.stat(path).st_mtime_ns}|{strength}")
    return unet, len(found)
