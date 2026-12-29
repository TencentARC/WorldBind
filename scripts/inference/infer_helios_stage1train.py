import json
import os

import torch

from scripts.inference import infer_helios as base_infer
from helios.utils.utils_base_stage1train import load_extra_components


_ORIGINAL_TRANSFORMER_FROM_PRETRAINED = base_infer.HeliosTransformer3DModel.from_pretrained
_ORIGINAL_PIPELINE_FROM_PRETRAINED = base_infer.HeliosPipeline.from_pretrained
_STAGE1TRAIN_TRANSFORMER_PATH = None


def _load_state_dict_maybe_assign(module, state_dict, strict=False):
    has_meta_params = any(param.is_meta for param in module.parameters())
    has_meta_buffers = any(buffer.is_meta for buffer in module.buffers())
    if has_meta_params or has_meta_buffers:
        try:
            return module.load_state_dict(state_dict, strict=strict, assign=True)
        except TypeError:
            pass
    return module.load_state_dict(state_dict, strict=strict)


def _load_tensor_from_transformer_checkpoint(transformer_path, tensor_key):
    from safetensors.torch import load_file

    transformer_dir = os.path.join(transformer_path, "transformer")
    model_file = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors")
    index_file = os.path.join(transformer_dir, "diffusion_pytorch_model.safetensors.index.json")

    if os.path.exists(model_file):
        state_dict = load_file(model_file)
        return state_dict.get(tensor_key)

    if os.path.exists(index_file):
        with open(index_file, "r") as f:
            weight_map = json.load(f).get("weight_map", {})
        shard_name = weight_map.get(tensor_key)
        if shard_name is not None:
            shard_path = os.path.join(transformer_dir, shard_name)
            state_dict = load_file(shard_path)
            return state_dict.get(tensor_key)

    return None


def _materialize_missing_helios_parameters(transformer, transformer_path):
    named_parameters = dict(transformer.named_parameters())
    initialized = []

    patch_weight = transformer.patch_embedding.weight.detach().clone()
    patch_bias = transformer.patch_embedding.bias.detach().clone()
    patch_weight = patch_weight[:, :16, :, :, :]

    patch_states = {
        "patch_short": {
            "weight": patch_weight.clone(),
            "bias": patch_bias.clone(),
        },
        "patch_mid": {
            "weight": patch_weight.repeat_interleave(2, dim=2)
            .repeat_interleave(2, dim=3)
            .repeat_interleave(2, dim=4)
            / 8.0,
            "bias": patch_bias.clone(),
        },
        "patch_long": {
            "weight": patch_weight.repeat_interleave(4, dim=2)
            .repeat_interleave(4, dim=3)
            .repeat_interleave(4, dim=4)
            / 64.0,
            "bias": patch_bias.clone(),
        },
    }

    for patch_name, patch_state in patch_states.items():
        weight_key = f"{patch_name}.weight"
        if weight_key in named_parameters and named_parameters[weight_key].is_meta:
            _load_state_dict_maybe_assign(getattr(transformer, patch_name), patch_state, strict=True)
            initialized.append(patch_name)

    scale_shift_key = "norm_out.scale_shift_table"
    if scale_shift_key in named_parameters and named_parameters[scale_shift_key].is_meta:
        scale_shift_table = _load_tensor_from_transformer_checkpoint(transformer_path, "scale_shift_table")
        if scale_shift_table is None:
            dim = named_parameters[scale_shift_key].shape[-1]
            scale_shift_table = torch.randn((1, 2, dim), dtype=torch.float32) / dim**0.5
        _load_state_dict_maybe_assign(transformer.norm_out, {"scale_shift_table": scale_shift_table}, strict=False)
        initialized.append(scale_shift_key)

    if initialized:
        print(f"Materialized missing Helios parameters from base transformer: {initialized}")


def _stage1train_transformer_from_pretrained(*args, **kwargs):
    global _STAGE1TRAIN_TRANSFORMER_PATH

    transformer_path = args[0] if args else kwargs.get("pretrained_model_name_or_path")
    transformer = _ORIGINAL_TRANSFORMER_FROM_PRETRAINED(*args, **kwargs)
    if transformer_path is not None:
        _materialize_missing_helios_parameters(transformer, transformer_path)
        _STAGE1TRAIN_TRANSFORMER_PATH = transformer_path
    return transformer


def _stage1train_pipeline_from_pretrained(*args, **kwargs):
    pipe = _ORIGINAL_PIPELINE_FROM_PRETRAINED(*args, **kwargs)
    if _STAGE1TRAIN_TRANSFORMER_PATH is not None:
        _materialize_missing_helios_parameters(pipe.transformer, _STAGE1TRAIN_TRANSFORMER_PATH)
    return pipe


base_infer.HeliosTransformer3DModel.from_pretrained = _stage1train_transformer_from_pretrained
base_infer.HeliosPipeline.from_pretrained = _stage1train_pipeline_from_pretrained
base_infer.load_extra_components = load_extra_components


if __name__ == "__main__":
    base_infer.main()
