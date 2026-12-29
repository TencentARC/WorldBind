"""Exact conditional stepping for one named optimizer parameter group.

DeepSpeed ZeRO-2 materializes a zero gradient for parameters that did not
participate in a forward pass.  AdamW would then still advance momentum,
weight decay, and its per-parameter step.  The pre-hook installed here turns
that synthetic zero back into ``grad=None`` for a deliberately skipped group,
matching native PyTorch's unused-parameter semantics without splitting the
single DeepSpeed engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class NamedOptimizerGroupStepControl:
    group_name: str
    skip: bool = False
    step_token: int | None = None
    observed_token: int | None = None
    observed_calls: int = 0
    cleared_parameters: int = 0

    def begin_step(self, *, skip: bool, step_token: int) -> None:
        self.skip = bool(skip)
        self.step_token = int(step_token)
        self.observed_token = None
        self.observed_calls = 0
        self.cleared_parameters = 0

    def assert_applied(self) -> None:
        if self.step_token is None:
            raise RuntimeError("conditional optimizer control was not initialized")
        if self.observed_token != self.step_token:
            raise RuntimeError(
                f"optimizer pre-hook did not observe group {self.group_name!r} "
                f"at step token {self.step_token}"
            )
        if self.observed_calls != 1:
            raise RuntimeError(
                f"optimizer pre-hook observed group {self.group_name!r} "
                f"{self.observed_calls} times at step token {self.step_token}; expected once"
            )
        if self.skip and self.cleared_parameters <= 0:
            raise RuntimeError(
                f"optimizer pre-hook did not clear group {self.group_name!r}"
            )


def install_named_group_step_control(
    optimizer: torch.optim.Optimizer,
    *,
    group_name: str,
) -> NamedOptimizerGroupStepControl:
    """Install a persistent step pre-hook for one exactly named group."""

    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(
            "conditional group stepping requires a native torch optimizer "
            f"before Accelerate preparation, got {type(optimizer).__name__}"
        )
    matches = [group for group in optimizer.param_groups if group.get("name") == group_name]
    if len(matches) != 1:
        raise RuntimeError(
            f"optimizer must contain exactly one group named {group_name!r}, "
            f"got {len(matches)}"
        )
    if not matches[0]["params"]:
        raise RuntimeError(f"optimizer group {group_name!r} is empty")

    control = NamedOptimizerGroupStepControl(group_name=str(group_name))

    def pre_step_hook(
        current_optimizer: torch.optim.Optimizer,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        del args, kwargs
        for group in current_optimizer.param_groups:
            if group.get("name") != control.group_name:
                continue
            control.observed_calls += 1
            control.observed_token = control.step_token
            if control.skip:
                for parameter in group["params"]:
                    parameter.grad = None
                    control.cleared_parameters += 1

    hook_handle = optimizer.register_step_pre_hook(pre_step_hook)
    # Keep an explicit owner reference for the complete optimizer lifetime.
    handles = getattr(optimizer, "_helios_conditional_step_hook_handles", None)
    if handles is None:
        handles = []
        setattr(optimizer, "_helios_conditional_step_hook_handles", handles)
    handles.append(hook_handle)
    return control


__all__ = [
    "NamedOptimizerGroupStepControl",
    "install_named_group_step_control",
]
