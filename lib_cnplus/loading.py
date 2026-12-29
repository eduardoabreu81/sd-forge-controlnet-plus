"""Loads a control model the way Forge Neo loads a diffusion model, and keeps the last ones: Forge's ControlNet asks
for its model again on every generation."""

import os
from collections import OrderedDict

import torch

_CACHE: "OrderedDict[tuple, object]" = OrderedDict()


def _key(path, computation_dtype):
    stat = os.stat(path)
    return os.path.normcase(os.path.abspath(path)), stat.st_mtime_ns, stat.st_size, computation_dtype


def _cache_size() -> int:
    from modules import shared

    return max(1, int(shared.opts.data.get("control_net_model_cache_size", 1)))


def cached(path, computation_dtype, build):
    """The ModelPatcher of a file. build(state_dict, metadata) returns (model class, arguments, name for the log)."""
    key = _key(path, computation_dtype)
    if key not in _CACHE:
        # room first: these models are several GB
        while len(_CACHE) >= _cache_size():
            _unload(_CACHE.popitem(last=False)[1])
        _CACHE[key] = _load(path, computation_dtype, build)
    _CACHE.move_to_end(key)
    return _CACHE[key]


def _unload(patcher):
    from backend import memory_management

    memory_management.unload_model(patcher)


def _load(path, computation_dtype, build):
    from backend import memory_management, utils
    from backend.operations import using_forge_operations
    from backend.patcher.base import ModelPatcher
    from backend.state_dict import convert_quantization, detect_quantization, load_state_dict
    from transformers.modeling_utils import no_init_weights

    state_dict, metadata = utils.load_torch_file(path, return_metadata=True)
    state_dict, metadata = convert_quantization(state_dict, metadata)
    model_class, arguments, name = build(state_dict, metadata)

    load_device = memory_management.get_torch_device()
    quantization = detect_quantization(state_dict, is_unet=True)
    file_dtype = utils.weight_dtype(state_dict)
    if quantization is not None:
        storage_dtype = torch.bfloat16
    elif file_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        storage_dtype = file_dtype
    else:
        storage_dtype = memory_management.unet_dtype(
            device=load_device, model_params=utils.calculate_parameters(state_dict),
            supported_dtypes=[torch.bfloat16, torch.float16, torch.float32], weight_dtype=file_dtype)

    with no_init_weights(), using_forge_operations(
            device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=storage_dtype != computation_dtype,
            sd_dtype=file_dtype, extra_dtype=quantization):
        model = model_class(**arguments)
    load_state_dict(model, state_dict, log_name=name)
    model.requires_grad_(False).eval()
    model.storage_dtype, model.computation_dtype = storage_dtype, computation_dtype
    return ModelPatcher(model, load_device=load_device, offload_device=memory_management.unet_offload_device())
