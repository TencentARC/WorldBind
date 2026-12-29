"""Inference-only LoRA layers preserving the trained BF16 execution order.

The public RepEncoder is a single self-contained model/checkpoint.  LoRA is
kept as an internal low-rank branch because folding it into the dense weights
changes BF16 autocast rounding and is not numerically equivalent to training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


LORA_RANK = 64
LORA_ALPHA = 32.0
LORA_SCALING = LORA_ALPHA / LORA_RANK
EXPECTED_REACHABLE_LORA_MODULES = 438


class LoRALinear(nn.Linear):
    def __init__(self, source: nn.Linear) -> None:
        super().__init__(
            source.in_features,
            source.out_features,
            bias=source.bias is not None,
            device=source.weight.device,
            dtype=source.weight.dtype,
        )
        self.lora_A = nn.Parameter(
            torch.empty(LORA_RANK, source.in_features, dtype=torch.float32),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.empty(source.out_features, LORA_RANK, dtype=torch.float32),
            requires_grad=False,
        )
        with torch.no_grad():
            self.weight.copy_(source.weight)
            if self.bias is not None:
                self.bias.copy_(source.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        base = F.linear(value, self.weight, self.bias)
        update = F.linear(F.linear(value, self.lora_A), self.lora_B)
        return base + update * LORA_SCALING


class LoRAConv2d(nn.Conv2d):
    def __init__(self, source: nn.Conv2d) -> None:
        if source.groups != 1 or source.kernel_size[0] != source.kernel_size[1]:
            raise ValueError("RepEncoder LoRA supports only square, ungrouped Conv2d")
        super().__init__(
            source.in_channels,
            source.out_channels,
            source.kernel_size,
            stride=source.stride,
            padding=source.padding,
            dilation=source.dilation,
            groups=source.groups,
            bias=source.bias is not None,
            padding_mode=source.padding_mode,
            device=source.weight.device,
            dtype=source.weight.dtype,
        )
        kernel = source.kernel_size[0]
        expanded_rank = LORA_RANK * kernel
        self.lora_A = nn.Parameter(
            torch.empty(expanded_rank, source.in_channels * kernel, dtype=torch.float32),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.empty(source.out_channels * kernel, expanded_rank, dtype=torch.float32),
            requires_grad=False,
        )
        with torch.no_grad():
            self.weight.copy_(source.weight)
            if self.bias is not None:
                self.bias.copy_(source.bias)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A).reshape_as(self.weight) * LORA_SCALING
        base = self._conv_forward(value, self.weight, self.bias)
        update = self._conv_forward(value, delta, None)
        return base + update


def clean_to_legacy_module_name(name: str) -> str | None:
    """Map every retained clean module to its training-checkpoint LoRA name."""

    if name.startswith("dino_tail.blocks."):
        parts = name.split(".")
        parts[2] = str(int(parts[2]) + 2)
        return "reconstructor.vggt.aggregator.patch_embed." + ".".join(parts[1:])
    if name.startswith(("vggt.frame_blocks.", "vggt.global_blocks.")):
        return "reconstructor.vggt.aggregator." + name.removeprefix("vggt.")
    if name.startswith("vggt.camera_mlp.") or name == "vggt.geo_feature_connector":
        return "reconstructor." + name.removeprefix("vggt.")
    if name == "repfeature.target_embedding":
        return "renderer.tgt_embedder.proj"
    if name.startswith("repfeature.blocks."):
        return "renderer.renderer_core.renderer_blocks." + name.removeprefix(
            "repfeature.blocks."
        )
    if name.startswith("repfeature.final_block."):
        return "renderer.renderer_core.renderer_blocks.9." + name.removeprefix(
            "repfeature.final_block."
        )
    return None


def _parent_and_child(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_reachable_lora(model: nn.Module) -> dict[str, str]:
    """Install all and only the 438 LoRA branches executed before block 10."""

    mapping: dict[str, str] = {}
    for clean_name, module in list(model.named_modules()):
        if not clean_name or not isinstance(module, (nn.Linear, nn.Conv2d)):
            continue
        legacy_name = clean_to_legacy_module_name(clean_name)
        if legacy_name is None:
            continue
        parent, child = _parent_and_child(model, clean_name)
        replacement: nn.Module
        if isinstance(module, nn.Linear):
            replacement = LoRALinear(module)
        else:
            replacement = LoRAConv2d(module)
        setattr(parent, child, replacement)
        mapping[clean_name] = legacy_name
    if len(mapping) != EXPECTED_REACHABLE_LORA_MODULES:
        raise RuntimeError(
            "RepEncoder reachable LoRA graph changed: "
            f"{len(mapping)} != {EXPECTED_REACHABLE_LORA_MODULES}"
        )
    return mapping


__all__ = [
    "EXPECTED_REACHABLE_LORA_MODULES",
    "LORA_ALPHA",
    "LORA_RANK",
    "LORA_SCALING",
    "LoRAConv2d",
    "LoRALinear",
    "clean_to_legacy_module_name",
    "inject_reachable_lora",
]
